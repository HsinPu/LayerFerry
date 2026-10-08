import json,struct
import numpy as np
import pytest
import torch
from tests.flash_fixture import make_flash
from layerferry.weights.store import GGUFModelStore
from layerferry.weights.flash_loader import discover_shards
from layerferry.weights.extended_reader import ExtendedGGUFReader
from layerferry.weights.quant_numpy import dequantize_numpy
from layerferry.backends.torch_quant import dequantize


@pytest.mark.parametrize("device",["cpu",pytest.param("cuda",marks=pytest.mark.skipif(not torch.cuda.is_available(),reason="No CUDA"))])
def test_q2_0_matches_scalar_byte_contract(device):
    rng=np.random.default_rng(723)
    blocks=rng.integers(0,256,(10,18),np.uint8)
    scales=np.linspace(-.125,.75,10,dtype=np.float16)
    blocks[:,:2]=scales[:,None].view(np.uint8)
    expected=np.array([(int(blocks[b,2+j//4])>>((j%4)*2)&3)-1 for b in range(10) for j in range(64)],np.float32).reshape(10,64)*scales.astype(np.float32)[:,None]
    raw=torch.from_numpy(blocks).to(device)
    out=dequantize(raw,"Q2_0",(10,64),torch.float32)
    np.testing.assert_array_equal(out.cpu().numpy(),expected)
    np.testing.assert_array_equal(dequantize_numpy(blocks,"Q2_0",(10,64)),expected)


def test_complete_shards_and_on_demand_rows(tmp_path):
    first,second,weights,_=make_flash(tmp_path,experts_q2=True)
    store=GGUFModelStore(first)
    assert store.manifest.architecture=="qwen4exp"
    assert len(store.manifest.shards)==2
    assert len(store.experts)==8
    assert "per_layer_token_embd.weight" not in store.tensors
    table=store.row_tables["per_layer_token_embd.weight"]
    np.testing.assert_array_equal(table.rows([1,7,1,255]),weights["per_layer_token_embd.weight"][[1,7,1,255]])
    assert store.inspect()["mapped_row_table_bytes"]==second.stat().st_size-ExtendedGGUFReader(second).data_offset
    assert store.experts[0,0].gate.data.flags.owndata
    with pytest.raises(ValueError,match="out of range"): table.rows([256])
    store.close()
    with pytest.raises(RuntimeError,match="closed"): table.rows([1])


def test_incomplete_or_truncated_shard_is_rejected(tmp_path):
    first,second,_,_=make_flash(tmp_path)
    renamed=second.with_suffix(".missing"); second.rename(renamed)
    with pytest.raises(ValueError,match="Incomplete"): GGUFModelStore(first)
    renamed.rename(second); second.write_bytes(second.read_bytes()[:-8])
    with pytest.raises(ValueError,match="bounds"): GGUFModelStore(first)


def test_every_shard_is_bound_to_hash_and_size(tmp_path):
    from layerferry.weights.gguf_loader import sha256_file
    first,second,_,_=make_flash(tmp_path)
    files=[{"file":p.name,"size":p.stat().st_size,"sha256":sha256_file(p)} for p in (first,second)]
    source={"files":files,"total_size":sum(f["size"] for f in files),"revision":"a"*40,"source_repo":"owner/model"}
    (tmp_path/"download-manifest.json").write_text(json.dumps(source))
    store=GGUFModelStore(first); store.close()
    source["files"]=[*files,None]
    (tmp_path/"download-manifest.json").write_text(json.dumps(source))
    with pytest.raises(ValueError,match="sidecar"): GGUFModelStore(first)
    source["files"]=files
    (tmp_path/"download-manifest.json").write_text(json.dumps(source))
    raw=bytearray(second.read_bytes());raw[-1]^=1;second.write_bytes(raw)
    with pytest.raises(ValueError,match="sidecar"): GGUFModelStore(first)
