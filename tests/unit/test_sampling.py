import torch
from layerferry.runtime.sampling import TextEmitter, sample_token


def test_greedy_ignores_sampling_filters():
    assert sample_token(torch.tensor([1., 5., 3.]), 0, 0.1, 1) == 1


def test_topk_one_always_selects_best():
    assert {sample_token(torch.tensor([1., 5., 3.]), 1, 1, 1) for _ in range(20)} == {1}


def test_stop_prefix_not_leaked_across_tokens():
    emitter = TextEmitter(["STOP"])
    assert emitter.update("answer S") == "answer "
    assert emitter.update("answer ST") == ""
    assert emitter.update("answer STOP rest") == ""
    assert emitter.stopped


def test_partial_stop_flushed_on_length():
    emitter = TextEmitter(["STOP"])
    assert emitter.update("ok ST") == "ok "
    assert emitter.update("ok ST", final=True) == "ST"


def test_utf8_partial_decode_withheld():
    emitter = TextEmitter([])
    assert emitter.update("hi \ufffd") == "hi "
    assert emitter.update("hi 好") == "好"


def test_unicode_stop_prefix_with_partial_utf8():
    emitter = TextEmitter(["你好"])
    assert emitter.update("answer 你\ufffd") == "answer "
    assert emitter.update("answer 你好") == ""
    assert emitter.stopped


def test_tiny_positive_temperature_uses_greedy_limit():
    assert sample_token(torch.tensor([1., 2.]), 1e-50, 1, 0) == 1
