from types import SimpleNamespace

import pytest

from layerferry.runtime.context import ContextLengthExceeded, token_budget
from layerferry.runtime.runner import Engine


def test_budget_includes_output_reserve_and_exact_boundary():
    result = token_budget(56, 8, 64)
    assert result["fits"] and result["remaining_tokens"] == 0
    assert result["total_tokens"] == 64 and result["excess_tokens"] == 0
    overflow = token_budget(57, 8, 64)
    assert not overflow["fits"] and overflow["excess_tokens"] == 1
    assert overflow["remaining_tokens"] == 0


@pytest.mark.parametrize("values", [(True, 8, 64), (-1, 8, 64), (1, 0, 64), (1, 8, None)])
def test_invalid_budget_is_not_a_fake_count(values):
    with pytest.raises(ValueError):
        token_budget(*values)


def test_runtime_exposes_typed_context_error_without_inference():
    engine = SimpleNamespace(ready=True, config=SimpleNamespace(runtime=SimpleNamespace(max_context=64)),
                             _options=lambda options: options, count_tokens=lambda messages: 57)
    with pytest.raises(ContextLengthExceeded) as raised:
        Engine.validate_request(engine, [{"role": "user", "content": "hello"}], {"max_tokens": 8})
    assert raised.value.prompt_tokens == 57 and raised.value.max_context == 64
