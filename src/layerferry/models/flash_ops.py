"""Correctness-oriented tensor algebra for qwen4exp's text path.

Equations follow the qwen4exp GGUF graph: per-stream grouped RMSNorm,
low-rank gated residual read/write, modulo GDN head pairing, and PLE hashing.
This is a Torch reference path, without Strata or llama.cpp runtime dependency.
"""
from __future__ import annotations
import math
import torch
import torch.nn.functional as F


def rms(value, weight, eps):
    return value * torch.rsqrt(value.square().mean(-1,keepdim=True)+eps) * weight


def hc_mix(residual, norm, down, up, inject, eps):
    streams,width=residual.shape
    normalized=rms(residual,norm.reshape(streams,width),eps)
    flat=normalized.reshape(-1)
    low=F.silu(F.linear(flat,down)/streams)
    gate=torch.sigmoid(F.linear(low,up)).reshape_as(residual)
    mixed=(normalized*gate).mean(0)
    scatter=None if inject is None else F.linear(flat,inject)
    return mixed,scatter


def hc_combine(residual, output, inject):
    return residual + output[None,:] * (2*torch.sigmoid(inject/residual.shape[0]))[:,None]


def causal_conv_step(value, history, kernel, dilation=1):
    taps=kernel.shape[-1]
    if history.shape != (value.numel(),(taps-1)*dilation):
        raise ValueError("Convolution history disagrees with kernel and dilation")
    padded=torch.cat((history,value[:,None]),dim=1)
    output=(padded[:,::dilation]*kernel).sum(-1)
    if history.shape[1]:
        history.copy_(padded[:,1:])
    return output


def gdn_step(state, query, key, value, log_decay, beta):
    # GGUF's value-head permutation repeats Q/K by MODULO, not by
    # repeat_interleave: value head h contracts Q/K head h % n_key_heads.
    heads=state.shape[0]
    mapping=torch.arange(heads,device=state.device)%key.shape[0]
    q=query.index_select(0,mapping)
    k=key.index_select(0,mapping)
    state.mul_(log_decay.exp()[:,None,None])
    prediction=torch.bmm(k[:,None,:],state).squeeze(1)
    delta=(value-prediction)*beta[:,None]
    state.add_(k[:,:,None]*delta[:,None,:])
    return torch.bmm(q[:,None,:],state).squeeze(1)


def partial_rope(value, positions, dim, base):
    if dim <= 0 or dim%2 or dim>value.shape[-1]:
        raise ValueError("Invalid partial rotary dimension")
    positions=torch.as_tensor(positions,device=value.device,dtype=value.dtype)
    inv=base**(-torch.arange(0,dim,2,device=value.device,dtype=value.dtype)/dim)
    angles=positions[...,None]*inv
    angles=torch.cat((angles,angles),dim=-1)
    while angles.ndim<value.ndim:
        angles=angles.unsqueeze(-2)
    first=value[...,:dim]
    half=dim//2
    rotated=torch.cat((-first[...,half:],first[...,:half]),dim=-1)
    return torch.cat((first*angles.cos()+rotated*angles.sin(),value[...,dim:]),dim=-1)


def ngram_rows(token, history, params):
    eos=params["ple_eos_id"]
    image=params.get("ple_image_id",eos)
    context=[eos if token==image else token]
    cut=False
    for distance in range(1,params["ple_ngram_size"]):
        previous=history[-distance] if distance<=len(history) else -1
        cut=cut or previous<0 or previous==eos or previous==image
        context.append(eos if cut else previous)
    mixed=0
    result=[]
    mask=(1<<64)-1
    for i,t in enumerate(context):
        mixed^=(t*params["ple_multipliers"][i])&mask
        if i==0: continue
        for group in range(params["ple_heads_per_ngram"]):
            h=(i-1)*params["ple_heads_per_ngram"]+group
            result.append(mixed%params["ple_vocab_sizes"][h]+params["ple_offsets"][h])
    return result


def qsa_indices(query, raw_keys, norm, ratio, budget, rope_dim, rope_base, eps):
    count=raw_keys.shape[0]
    width=min(count,budget+ratio-1)
    if count<=width:
        return torch.arange(count,device=raw_keys.device)
    complete=count//ratio
    pooled=raw_keys[:complete*ratio].reshape(complete,ratio,-1).mean(1)
    pooled=rms(pooled,norm,eps)
    positions=torch.arange(complete,device=raw_keys.device)*ratio
    keys=partial_rope(pooled,positions,rope_dim,rope_base)
    scores=torch.relu(query@keys.T).sum(0)
    # GGUF graph uses fixed width budget+r-1, with the incomplete tail
    # assigned finite +1e9 bias. Equal scores select smaller CELL IDs first.
    cells=scores.repeat_interleave(ratio)
    tail=torch.full((count-complete*ratio,),1e9,device=raw_keys.device,dtype=scores.dtype)
    selected=torch.argsort(torch.cat((cells,tail)),descending=True,stable=True)[:width]
    return torch.sort(selected).values
