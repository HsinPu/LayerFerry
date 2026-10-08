"""Complete, verified shard sets for qwen4exp; no partial-model fallback."""
from __future__ import annotations
import json,re,logging
from pathlib import Path
from types import SimpleNamespace
import gguf
from .extended_reader import ExtendedGGUFReader
from .gguf_loader import sha256_file
from .types import ModelManifest,QUANT_LAYOUTS,packed_nbytes


def discover_shards(path):
    path=Path(path)
    match=re.fullmatch(r"(.+)-(\d{5})-of-(\d{5})\.gguf",path.name)
    if not match:
        return [path]
    stem,_,total=match.groups()
    if not 1 <= int(total) <= 64:
        raise ValueError("Invalid GGUF shard count")
    files=[path.parent/f"{stem}-{i:05d}-of-{int(total):05d}.gguf" for i in range(1,int(total)+1)]
    missing=[p.name for p in files if not p.is_file()]
    if missing:
        raise ValueError(f"Incomplete GGUF shard set: {missing}")
    return files


def read_flash_gguf(path, expected_sha256=None, *, adapter=None):
    from layerferry.models.adapters.registry import get_adapter
    if adapter is not None:
        adapter = get_adapter(adapter.architecture)
    paths=discover_shards(path)
    readers,tensors,identities=[],[],[]
    names=set()
    for index,sp in enumerate(paths):
        with sp.open("rb") as stream:
            header=stream.read(24)
        if len(header) != 24 or header[:8] != b"GGUF\x03\x00\x00\x00":
            raise ValueError("Only complete little-endian GGUF version 3 is supported")
        logging.getLogger(__name__).info("Verifying model shard %s", sp.name)
        digest=sha256_file(sp)
        if sp == Path(path) and expected_sha256 is not None:
            if not isinstance(expected_sha256,str) or not re.fullmatch(r"[0-9a-fA-F]{64}",expected_sha256):
                raise ValueError("expected_sha256 must be a 64-character hex digest")
            if digest != expected_sha256.lower():
                raise ValueError(f"GGUF SHA256 mismatch: {sp.name}")
        r=ExtendedGGUFReader(sp,mode="r")
        metadata={k:v.contents() for k,v in r.fields.items() if not k.startswith("GGUF.")}
        if len(paths)>1 and (metadata.get("split.no") != index or metadata.get("split.count") != len(paths)):
            raise ValueError("GGUF split metadata disagrees with complete shard filenames")
        if r.endianess != gguf.GGUFEndian.LITTLE:
            raise ValueError("Only little-endian GGUF is supported")
        if r.alignment <= 0 or r.alignment & (r.alignment-1):
            raise ValueError("GGUF tensor alignment must be a positive power of two")
        intervals=[]
        for t in r.tensors:
            if t.name in names:
                raise ValueError(f"Duplicate tensor across GGUF shards: {t.name}")
            names.add(t.name)
            if (t.data_offset-r.data_offset) % r.alignment:
                raise ValueError(f"{t.name}: invalid tensor alignment")
            intervals.append((t.data_offset,t.data_offset+t.n_bytes))
            tensors.append(SimpleNamespace(**t._asdict(), source_path=sp))
        intervals.sort()
        if any(a[1]>b[0] for a,b in zip(intervals,intervals[1:])):
            raise ValueError("Overlapping GGUF tensor byte ranges")
        readers.append((r,metadata))
        identities.append({"file":sp.name,"size":sp.stat().st_size,"sha256":digest})
    metadata=readers[0][1]
    if len(paths)>1:
        for _,m in readers:
            if m.get("split.tensors.count") != len(tensors):
                raise ValueError("GGUF split tensor count disagrees with complete tensor set")
            for key,value in m.items():
                if key in metadata and key not in {"split.no"} and metadata[key] != value:
                    raise ValueError(f"GGUF shard metadata mismatch: {key}")
    from layerferry.models.adapters.registry import get_adapter
    architecture = metadata.get("general.architecture")
    try:
        actual_adapter = get_adapter(architecture)
    except ValueError as error:
        raise ValueError(f"Unsupported GGUF architecture: {architecture!r}; only Qwen3.8-Flash-Next is supported") from error
    adapter = adapter or actual_adapter
    if adapter.architecture != "qwen4exp" or metadata.get("general.architecture") != adapter.architecture:
        raise ValueError("Configured adapter disagrees with GGUF architecture")
    dimensions=adapter.manifest_dimensions(metadata)
    tokens=metadata.get("tokenizer.ggml.tokens")
    if not isinstance(tokens,list) or not tokens or any(not isinstance(t,str) for t in tokens):
        raise ValueError("GGUF tokenizer vocabulary is required")
    expected=adapter.tensor_shapes(dimensions,len(tokens))
    if set(expected) != names:
        raise ValueError(f"Unsupported model tensor layout: missing={sorted(set(expected)-names)}, unexpected={sorted(names-set(expected))}")
    infos=[]
    quant_types=set()
    for t in tensors:
        shape=tuple(int(x) for x in reversed(t.shape.tolist()))
        kind=t.tensor_type.name
        if shape != expected[t.name]:
            raise ValueError(f"{t.name}: expected Torch shape {expected[t.name]}, got {shape}")
        if "_exps.weight" in t.name and kind not in {"Q2_0","F32","F16"}:
            raise ValueError(f"{t.name}: Flash-Next routed expert type {kind} is not implemented")
        quant_types.add(kind)
        block,size=QUANT_LAYOUTS[kind]
        infos.append({"name":t.name,"shape":shape,"ggml_shape":t.shape.tolist(),"quant_type":kind,
            "block_size":block,"type_size":size,"nbytes":t.n_bytes,"data_offset":t.data_offset,
            "shard":t.source_path.name})
    eos=metadata.get("tokenizer.ggml.eos_token_id")
    eos_ids=tuple(eos) if isinstance(eos,list) else (eos,)
    if not eos_ids or any(type(t) is not int or not 0<=t<len(tokens) for t in eos_ids):
        raise ValueError("Invalid GGUF EOS token ID")
    p = dimensions["architecture_params"]
    if not all(0 <= p[key] < len(tokens) for key in ("ple_eos_id", "ple_image_id")):
        raise ValueError("PLE special token ID is outside vocabulary")
    eos_ids = tuple(dict.fromkeys((*eos_ids, p["ple_eos_id"])))
    revision=source_repo=None
    sidecar=Path(path).parent/"download-manifest.json"
    if sidecar.is_file():
        try:
            source=json.loads(sidecar.read_text(encoding="utf8"))
        except (ValueError, UnicodeError) as error:
            raise ValueError("Invalid GGUF source sidecar JSON") from error
        if (not isinstance(source, dict) or not isinstance(source.get("files"), list)
                or any(not isinstance(entry, dict) for entry in source["files"])):
            raise ValueError("GGUF source sidecar requires a complete shard list")
        claims=[{k:f.get(k) for k in ("file","size","sha256")} for f in source["files"]]
        if claims != identities or source.get("total_size") != sum(f["size"] for f in identities):
            raise ValueError("GGUF source sidecar does not match every verified shard/hash/size")
        revision,source_repo=source.get("revision"),source.get("source_repo")
        if not isinstance(revision,str) or not re.fullmatch(r"[a-f0-9]{40}",revision):
            raise ValueError("GGUF source revision must be a pinned 40-character hash")
        if not isinstance(source_repo,str) or not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+",source_repo):
            raise ValueError("Invalid GGUF source repository")
    manifest=ModelManifest(architecture="qwen4exp",**dimensions,vocab_size=len(tokens),eos_ids=eos_ids,
        quantization_types=tuple(sorted(quant_types)),sha256=identities[0]["sha256"],
        file_size=sum(f["size"] for f in identities),revision=revision,source_repo=source_repo,
        tensors=tuple(infos),shards=tuple(identities),schema_version=3)
    return SimpleNamespace(tensors=tensors,readers=[r for r,_ in readers]),metadata,manifest
