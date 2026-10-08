"""Independent equation/oracle checks plus incremental state integration."""
import json,math
from pathlib import Path
from threading import Event
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from tests.flash_fixture import make_flash
from layerferry.models import flash_ops as ops
from layerferry.models.qwen4_exp import Qwen4ExpModel
from layerferry.weights.store import GGUFModelStore
from layerferry.weights.quant_numpy import dequantize_numpy


def test_hyper_connection_matches_grouped_numpy_equations():
    rng=np.random.default_rng(412)
    arrays=[rng.normal(0,.2,s).astype(np.float32) for s in ((3,8),(24,),(4,24),(24,4),(3,24))]
    R,norm,down,up,inject=arrays
    xn=R/np.sqrt((R*R).mean(-1,keepdims=True)+1e-6)*norm.reshape(3,8)
    lo=down@xn.ravel()/3;lo=lo/(1+np.exp(-lo))
    gate=1/(1+np.exp(-(up@lo)))
    expected=(xn*gate.reshape(3,8)).mean(0)
    mixed,scatter=ops.hc_mix(*[torch.from_numpy(a) for a in arrays],1e-6)
    np.testing.assert_allclose(mixed.numpy(),expected,rtol=1e-6,atol=1e-7)
    np.testing.assert_allclose(scatter.numpy(),inject@xn.ravel(),rtol=1e-6,atol=1e-7)
    out=np.arange(8,dtype=np.float32)/8
    expected_R=R+out[None,:]*2/(1+np.exp(-(inject@xn.ravel()/3)))[:,None]
    np.testing.assert_allclose(ops.hc_combine(torch.from_numpy(R),torch.from_numpy(out),scatter),expected_R,rtol=1e-6,atol=1e-7)


def test_gdn_decay_then_rank_one_update_modulo_heads():
    rng=np.random.default_rng(732)
    state=rng.normal(0,.1,(6,3,3)).astype(np.float32)
    q=rng.normal(0,.2,(2,3)).astype(np.float32)
    k=rng.normal(0,.3,(2,3)).astype(np.float32)
    v=rng.normal(0,.4,(6,3)).astype(np.float32)
    decay=np.linspace(-.8,-.1,6,dtype=np.float32)
    beta=np.linspace(.1,.9,6,dtype=np.float32)
    expected_state=state.copy();expected=np.zeros((6,3),np.float32)
    for h in range(6):
        s=expected_state[h]*np.exp(decay[h])
        correction=beta[h]*(v[h]-k[h%2]@s)
        s=s+np.outer(k[h%2],correction)
        expected_state[h]=s;expected[h]=q[h%2]@s
    actual_state=torch.from_numpy(state.copy())
    actual=ops.gdn_step(actual_state,*[torch.from_numpy(a) for a in (q,k,v,decay,beta)])
    np.testing.assert_allclose(actual.numpy(),expected,rtol=2e-6,atol=1e-7)
    np.testing.assert_allclose(actual_state.numpy(),expected_state,rtol=2e-6,atol=1e-7)


def test_causal_dilated_convolution_uses_normalized_history():
    history=torch.zeros(2,9)
    kernel=torch.tensor([[1.,2.,3.,4.],[5.,6.,7.,8.]])
    values=[torch.tensor([float(i),-float(i)]) for i in range(12)]
    for t,x in enumerate(values):
        expected=sum(kernel[:,j]*(values[t-(3-j)*3] if t>=(3-j)*3 else torch.zeros(2)) for j in range(4))
        actual=ops.causal_conv_step(x,history,kernel,3)
        torch.testing.assert_close(actual,expected,rtol=0,atol=0)


def test_ngram_matches_published_independent_hash_vectors():
    p={"ple_eos_id":248044,"ple_ngram_size":3,"ple_heads_per_ngram":8,
        "ple_multipliers":[23703573157769,20109073645365,8052911324071],
        "ple_vocab_sizes":[20000003,20000023,20000033,20000047,20000059,20000063,20000069,20000077,20000081,20000093,20000107,20000147,20000153,20000159,20000161,20000171],
        "ple_offsets":[0,20000003,40000026,60000059,80000106,100000165,120000228,140000297,160000374,180000455,200000548,220000655,240000802,260000955,280001114,300001275]}
    cases=json.loads((Path(__file__).parents[1]/"fixtures/flash_hash_oracle.json").read_text())
    assert len(cases)>=6
    for case in cases:
        for i,token in enumerate(case["tokens"]):
            assert ops.ngram_rows(token,case["prev"][i*2:i*2+2],p)==case["rows"][i*16:i*16+16]


def test_partial_rope_preserves_unrotated_channels():
    x=torch.arange(16,dtype=torch.float32).reshape(2,8)
    actual=ops.partial_rope(x,3,4,10000.)
    frequency=np.array([3.,.03],np.float32)
    expected=x.numpy().copy()
    for h in range(2):
        for j in range(2):
            a,b=x[h,j].item(),x[h,j+2].item()
            expected[h,j]=a*np.cos(frequency[j])-b*np.sin(frequency[j])
            expected[h,j+2]=b*np.cos(frequency[j])+a*np.sin(frequency[j])
    np.testing.assert_allclose(actual,expected,rtol=2e-6,atol=1e-6)
    assert torch.equal(actual[:,4:],x[:,4:])


def test_qsa_fixed_cell_width_stable_ties_and_tail():
    # All scores tie, so earlier cells win; incomplete tail has +1e9 bias.
    q=torch.zeros(2,8);norm=torch.ones(8)
    even=ops.qsa_indices(q,torch.zeros(8,8),norm,2,4,4,10000.,1e-6)
    odd=ops.qsa_indices(q,torch.zeros(9,8),norm,2,4,4,10000.,1e-6)
    assert even.tolist()==[0,1,2,3,4]
    assert odd.tolist()==[0,1,2,3,8]


@pytest.mark.parametrize("quantized",[False,True])
def test_complete_forward_has_identical_chunked_state(tmp_path,quantized):
    first,_,_,_=make_flash(tmp_path,experts_q2=quantized)
    store=GGUFModelStore(first)
    def execute(layer,expert_id,hidden,phase):
        expert=store.experts[layer,expert_id]
        mats=[torch.from_numpy(dequantize_numpy(p.data,p.quant_type,p.shape).copy()) for p in (expert.gate,expert.up,expert.down)]
        return F.linear(F.silu(F.linear(hidden,mats[0]))*F.linear(hidden,mats[1]),mats[2])
    model=Qwen4ExpModel(store,"cpu",execute)
    full,split=model.create_state(),model.create_state()
    ids=[10,11,12,3,14,15,16,17,18,19,20]
    whole=model.forward(ids,full,"prefill")
    chunked=torch.cat([model.forward(ids[:3],split,"prefill"),model.forward(ids[3:8],split,"prefill"),model.forward(ids[8:],split,"decode")],1)
    torch.testing.assert_close(whole,chunked,rtol=0,atol=0)
    assert full.length==split.length==len(ids)
    assert full.nbytes>0
    for a,b in zip(full.keys+full.values+full.gdn_states,split.keys+split.values+split.gdn_states):
        if a is not None: torch.testing.assert_close(a,b,rtol=0,atol=0)
    next_a=model.forward([21],full,"decode");next_b=model.forward([21],split,"decode")
    torch.testing.assert_close(next_a,next_b,rtol=0,atol=0)
    cancelled=Event();cancelled.set()
    fresh=model.create_state()
    with pytest.raises(InterruptedError): model.forward([22],fresh,"prefill",cancelled)
    assert fresh.nbytes==fresh.length==0
    full.clear();split.clear()
    assert full.nbytes==full.length==0
    store.close()
