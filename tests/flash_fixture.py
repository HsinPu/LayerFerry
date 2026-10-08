"""Small complete binary GGUF fixture, including custom type 42 and a PLE shard."""
from pathlib import Path
import struct
import numpy as np
from layerferry.models.adapters.qwen4_exp import Qwen4ExpAdapter


def string(s):
    b=s.encode("utf8"); return struct.pack("<Q",len(b))+b


def value(v):
    if isinstance(v,str): return struct.pack("<I",8)+string(v)
    if isinstance(v,float): return struct.pack("<If",6,v)
    if isinstance(v,int): return struct.pack("<IQ",10,v)
    if isinstance(v,list):
        kind=8 if v and isinstance(v[0],str) else 10
        body=b"".join(string(x) if kind==8 else struct.pack("<Q",x) for x in v)
        return struct.pack("<IIQ",9,kind,len(v))+body
    raise TypeError(type(v))


def write_shard(path,metadata,tensors):
    records,data=[],bytearray()
    for name,shape,type_id,raw in tensors:
        offset=(len(data)+31)//32*32
        data.extend(b"\0"*(offset-len(data))); data.extend(raw)
        dims=tuple(reversed(shape))
        records.append(string(name)+struct.pack("<I",len(dims))+struct.pack("<"+"Q"*len(dims),*dims)+struct.pack("<IQ",type_id,offset))
    header=b"GGUF"+struct.pack("<IQQ",3,len(tensors),len(metadata))
    header+=b"".join(string(k)+value(v) for k,v in metadata.items())+b"".join(records)
    header+=b"\0"*((-len(header))%32)
    Path(path).write_bytes(header+data)


def make_flash(tmp_path, *, experts_q2=False, missing=None, bad_shape=None):
    a=Qwen4ExpAdapter(); p="qwen4exp."
    meta={"general.architecture": "qwen4exp",
        p+"block_count":2,p+"expert_count":4,p+"expert_used_count":2,
        p+"embedding_length":128,p+"expert_feed_forward_length":64,p+"context_length":64,
        p+"attention.head_count":2,p+"attention.head_count_kv":1,p+"attention.key_length":16,p+"attention.value_length":16,
        p+"attention.layer_norm_rms_epsilon":1e-6,p+"rope.freq_base":10000.,
        p+"ssm.state_size":16,p+"ssm.group_count":2,p+"ssm.time_step_rank":4,p+"ssm.conv_kernel":4,p+"ssm.inner_size":64,
        p+"expert_shared_feed_forward_length":64,p+"hyper_connection.count":2,p+"hyper_connection.low_rank":8,
        p+"full_attention_interval":2,p+"rope.dimension_count":8,p+"attention.indexer.head_count":2,
        p+"attention.indexer.key_length":16,p+"attention.indexer.top_k":4,p+"attention.compress_ratios":[0,2],
        p+"ple.ngram_size":3,p+"ple.heads_per_ngram":2,p+"ple.conv_kernel":4,
        p+"embedding_length_per_layer_input":32,p+"ple.eos_token_id":3,p+"ple.image_token_id":4,
        p+"ple.layers":[0],p+"ple.layer_multipliers":[23703573157769,20109073645365,8052911324071],
        p+"ple.head_offsets":[0,7,18,31],p+"ple.head_vocab_sizes":[7,11,13,17],
        "tokenizer.ggml.tokens":[f"token-{i}" for i in range(64)],"tokenizer.ggml.eos_token_id":3,
        "split.count":2}
    dims=a.manifest_dimensions(meta)
    shapes=a.tensor_shapes(dims,64)
    rng=np.random.default_rng(832)
    weights={}; tensors=[]
    for name,shape in shapes.items():
        if name=="per_layer_token_embd.weight" or name==missing: continue
        if name==bad_shape: shape=(*shape[:-1],shape[-1]*2)
        scale=.12/np.sqrt(shape[-1])
        w=rng.normal(0,scale,shape).astype(np.float32)
        if "norm" in name: w.fill(1.)
        if name.endswith("ssm_a"): w.fill(-.5)
        if name.endswith("ssm_dt.bias"): w.fill(.1)
        if experts_q2 and "_exps.weight" in name:
            count=w.size//64
            blocks=np.zeros((count,18),np.uint8)
            blocks[:,:2]=np.full((count,1),.03125,np.float16).view(np.uint8)
            blocks[:,2:]=rng.integers(0,256,(count,16),dtype=np.uint8)
            weights[name]=blocks
            tensors.append((name,shape,42,blocks.tobytes()))
        else:
            weights[name]=w
            tensors.append((name,shape,0,w.tobytes()))
    rows=rng.normal(0,.02,shapes["per_layer_token_embd.weight"]).astype(np.float32)
    weights["per_layer_token_embd.weight"]=rows
    table=[("per_layer_token_embd.weight",rows.shape,0,rows.tobytes())]
    meta["split.tensors.count"]=len(tensors)+1
    first=tmp_path/"flash-00001-of-00002.gguf"; second=tmp_path/"flash-00002-of-00002.gguf"
    write_shard(first,{**meta,"split.no":0},tensors)
    write_shard(second,{k:meta[k] for k in ("split.count","split.tensors.count")}|{"split.no":1},table)
    return first,second,weights,meta
