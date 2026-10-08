"""Experimental Qwen3.8-Flash-Next GGUF text forward with packed RAM experts."""
from __future__ import annotations
from dataclasses import dataclass,field
import math
import logging
import torch
import torch.nn.functional as F
from . import flash_ops as ops
from layerferry.runtime.route_plan import build_layer_routes
from layerferry.runtime.expert_merge import merge_expert_output


@dataclass
class FlashState:
    keys: list
    values: list
    index_keys: list
    gdn_states: list
    conv_states: list
    ple_states: dict=field(default_factory=dict)
    token_history: list[int]=field(default_factory=list)
    length: int=0

    @property
    def nbytes(self):
        tensors=self.keys+self.values+self.index_keys+self.gdn_states+self.conv_states+list(self.ple_states.values())
        return sum(t.numel()*t.element_size() for t in tensors if t is not None)

    def clear(self):
        for items in (self.keys,self.values,self.index_keys,self.gdn_states,self.conv_states,self.token_history):
            items.clear()
        self.ple_states.clear()
        self.length=0


class Qwen4ExpModel:
    def __init__(self, store, device, expert_execute, *, expert_layer_execute=None):
        self.store,self.manifest,self.device=store,store.manifest,torch.device(device)
        if self.manifest.architecture!="qwen4exp":
            raise ValueError("Flash-Next requires qwen4exp geometry")
        self.params=self.manifest.architecture_params
        self.expert_execute,self.expert_layer_execute=expert_execute,expert_layer_execute
        self.weights={}
        for name in store.tensors:
            self.weights[name]=store.dense(name,device=self.device,dtype=torch.float32)
            store.clear_dense_cache()
        self.resident_bytes=sum(t.numel()*t.element_size() for t in self.weights.values())

    def create_state(self):
        layers=self.manifest.n_layers
        return FlashState(*[[None]*layers for _ in range(5)])

    def _zeros(self, shape):
        return torch.zeros(shape,device=self.device,dtype=torch.float32)

    def _mix(self, residual, prefix, *, output=False):
        w=self.weights
        return ops.hc_mix(residual,w[prefix+"_norm.weight"],w[prefix+"_down.weight"],w[prefix+"_up.weight"],
            None if output else w[prefix+"_inject.weight"],self.manifest.rms_eps)

    def _ple(self, residual, token, state, layer):
        p,m,w=self.params,self.manifest,self.weights
        b=f"blk.{layer}."
        ids=ops.ngram_rows(token,state.token_history,p)
        rows=self.store.row_tables["per_layer_token_embd.weight"].rows(ids)
        embedding=torch.from_numpy(rows.reshape(-1)).to(self.device)
        key=F.linear(embedding,w[b+"ple_key.weight"]).reshape_as(residual)
        value=F.linear(embedding,w[b+"ple_value.weight"])
        key=ops.rms(key,w[b+"ple_norm_key.weight"].reshape_as(residual),m.rms_eps)
        query=ops.rms(residual,w[b+"ple_norm_query.weight"].reshape_as(residual),m.rms_eps)
        score=(key*query).sum(-1)/math.sqrt(m.n_embd)
        gate=torch.sigmoid(torch.sign(score)*score.abs().clamp_min(1e-6).sqrt())
        gated=value[None,:]*gate[:,None]
        normalized=ops.rms(gated,w[b+"ple_norm_conv.weight"].reshape_as(residual),m.rms_eps).reshape(-1)
        if layer not in state.ple_states:
            state.ple_states[layer]=self._zeros((normalized.numel(),(p["ple_conv_kernel"]-1)*p["ple_ngram_size"]))
        convolution=ops.causal_conv_step(normalized,state.ple_states[layer],w[b+"ple_conv1d.weight"],p["ple_ngram_size"])
        return residual+gated+F.silu(convolution).reshape_as(residual)

    def _gdn(self, current, state, layer):
        p,m,w=self.params,self.manifest,self.weights
        b=f"blk.{layer}."; s,nk,nv=p["ssm_state_size"],p["ssm_key_heads"],p["ssm_value_heads"]
        qkv=F.linear(current,w[b+"attn_qkv.weight"])
        if state.conv_states[layer] is None:
            state.conv_states[layer]=self._zeros((qkv.numel(),p["ssm_conv_kernel"]-1))
            state.gdn_states[layer]=self._zeros((nv,s,s))
        convolved=F.silu(ops.causal_conv_step(qkv,state.conv_states[layer],w[b+"ssm_conv1d.weight"]))
        q,k,v=torch.split(convolved,[s*nk,s*nk,s*nv])
        q,k,v=q.reshape(nk,s),k.reshape(nk,s),v.reshape(nv,s)
        q=q*torch.rsqrt(q.square().sum(-1,keepdim=True)+m.rms_eps)/math.sqrt(s)
        k=k*torch.rsqrt(k.square().sum(-1,keepdim=True)+m.rms_eps)
        decay=F.softplus(F.linear(current,w[b+"ssm_alpha.weight"])+w[b+"ssm_dt.bias"])*w[b+"ssm_a"]
        beta=torch.sigmoid(F.linear(current,w[b+"ssm_beta.weight"]))
        out=ops.gdn_step(state.gdn_states[layer],q,k,v,decay,beta)
        z=F.linear(current,w[b+"attn_gate.weight"]).reshape(nv,s)
        gated=ops.rms(out,w[b+"ssm_norm.weight"],m.rms_eps)*torch.sigmoid(z)
        return F.linear(gated.reshape(-1),w[b+"ssm_out.weight"])

    def _qsa(self, current, state, layer):
        p,m,w=self.params,self.manifest,self.weights
        b=f"blk.{layer}."; dim=m.head_dim
        # Query/gate are interleaved PER HEAD in GGUF, not two whole vectors.
        full=F.linear(current,w[b+"attn_q.weight"]).reshape(m.n_heads,2,dim)
        query=ops.rms(full[:,0],w[b+"attn_q_norm.weight"],m.rms_eps)
        key=ops.rms(F.linear(current,w[b+"attn_k.weight"]).reshape(m.n_kv_heads,dim),w[b+"attn_k_norm.weight"],m.rms_eps)
        value=F.linear(current,w[b+"attn_v.weight"]).reshape(m.n_kv_heads,dim)
        query=ops.partial_rope(query,state.length,p["rope_dim"],m.rope_base)
        key=ops.partial_rope(key,state.length,p["rope_dim"],m.rope_base)
        index_key=F.linear(current,w[b+"indexer.k_proj.weight"])
        previous=state.keys[layer]
        state.keys[layer]=key[:,None,:] if previous is None else torch.cat((previous,key[:,None,:]),1)
        previous=state.values[layer]
        state.values[layer]=value[:,None,:] if previous is None else torch.cat((previous,value[:,None,:]),1)
        previous=state.index_keys[layer]
        state.index_keys[layer]=index_key[None,:] if previous is None else torch.cat((previous,index_key[None,:]),0)
        index_query=F.linear(current,w[b+"indexer.q_proj.weight"]).reshape(p["indexer_heads"],p["indexer_dim"])
        index_query=ops.rms(index_query,w[b+"indexer.q_norm.weight"],m.rms_eps)
        index_query=ops.partial_rope(index_query,state.length,p["rope_dim"],m.rope_base)
        ids=ops.qsa_indices(index_query,state.index_keys[layer],w[b+"indexer.k_norm.weight"],
            p["compress_ratios"][layer],p["indexer_top_k"],p["rope_dim"],m.rope_base,m.rms_eps)
        # GGUF GQA pairing is contiguous groups of queries per KV head.
        keys=state.keys[layer].index_select(1,ids).repeat_interleave(m.n_heads//m.n_kv_heads,0)
        values=state.values[layer].index_select(1,ids).repeat_interleave(m.n_heads//m.n_kv_heads,0)
        scores=torch.einsum("hd,htd->ht",query,keys)/math.sqrt(dim)
        output=torch.einsum("ht,htd->hd",scores.softmax(-1),values)*torch.sigmoid(full[:,1])
        return F.linear(output.reshape(-1),w[b+"attn_output.weight"])

    def _moe(self, current, layer, phase, cancel, trace):
        m,w=self.manifest,self.weights; b=f"blk.{layer}."
        flat=current[None,:]
        router=F.linear(flat,w[b+"ffn_gate_inp.weight"])
        probabilities=router.softmax(-1)
        selected=torch.argsort(probabilities,descending=True,stable=True)[:,:m.n_experts_used]
        weights=probabilities.gather(-1,selected)
        weights=weights/weights.sum(-1,keepdim=True)
        selected_cpu=selected.cpu()
        routes=build_layer_routes(selected_cpu,weights,m.n_experts)
        if self.expert_layer_execute is not None:
            output=self.expert_layer_execute(layer,flat,routes,phase,cancel)
            if output.shape!=flat.shape or output.device!=flat.device or output.dtype!=flat.dtype:
                raise ValueError("Expert layer output must match model hidden states")
        else:
            output=torch.zeros_like(flat)
            for route in routes.groups:
                if cancel is not None and cancel.is_set():
                    raise InterruptedError("Request cancelled")
                indices,_=route.indices(self.device)
                result=self.expert_execute(layer,route.expert_id,flat.index_select(0,indices),phase)
                merge_expert_output(output,route,weights,result)
        shared=F.linear(F.silu(F.linear(current,w[b+"ffn_gate_shexp.weight"]))*F.linear(current,w[b+"ffn_up_shexp.weight"]),w[b+"ffn_down_shexp.weight"])
        shared=shared*torch.sigmoid(torch.dot(current,w[b+"ffn_gate_inp_shexp.weight"]))
        if trace is not None:
            trace.update(selected=selected_cpu,routing_weights=weights.detach().cpu(),router_logits=router.detach().cpu())
        return output[0]+shared

    @torch.inference_mode()
    def forward(self, token_ids, kv, phase, cancel=None, trace=None):
        m,p=self.manifest,self.params
        if not token_ids or kv.length+len(token_ids)>m.n_ctx or any(type(t) is not int or not 0<=t<m.vocab_size for t in token_ids):
            raise ValueError("Token sequence is empty, invalid or exceeds native context")
        logging.getLogger(__name__).info("Flash-Next %s: positions %d..%d",phase,kv.length,kv.length+len(token_ids)-1)
        logits=[]
        # Sequential reference recurrence makes arbitrary prefill chunks exactly
        # equivalent to incremental decode. Optimized scan/prefill is future work.
        for token in token_ids:
            residual=self.weights["token_embd.weight"][token].repeat(p["hc_count"],1)
            for layer in range(m.n_layers):
                if cancel is not None and cancel.is_set():
                    raise InterruptedError("Request cancelled")
                if layer in p["ple_layers"]:
                    residual=self._ple(residual,token,kv,layer)
                current,inject=self._mix(residual,f"blk.{layer}.hc_attn")
                mixed=self._qsa(current,kv,layer) if p["compress_ratios"][layer] else self._gdn(current,kv,layer)
                residual=ops.hc_combine(residual,mixed,inject)
                current,inject=self._mix(residual,f"blk.{layer}.hc_ffn")
                layer_trace={} if trace is not None else None
                output=self._moe(current,layer,phase,cancel,layer_trace)
                residual=ops.hc_combine(residual,output,inject)
                if trace is not None:
                    layer_trace["hidden"]=residual.detach().cpu()
                    trace[layer]=layer_trace
            final,_=self._mix(residual,"output_hc",output=True)
            logits.append(F.linear(final,self.weights["output.weight"]))
            kv.token_history.append(p["ple_eos_id"] if token==p["ple_image_id"] else token)
            del kv.token_history[:max(0,len(kv.token_history)-(p["ple_ngram_size"]-1))]
            kv.length+=1
        result=torch.stack(logits)[None,:,:]
        if not torch.isfinite(result).all().item():
            raise RuntimeError("Non-finite Flash-Next model logits")
        return result
