"""Context budgets shared by the runtime and HTTP adapter; no GPU work."""


class ContextLengthExceeded(ValueError):
    def __init__(self, prompt_tokens: int, max_tokens: int, max_context: int):
        self.prompt_tokens = prompt_tokens
        self.max_tokens = max_tokens
        self.max_context = max_context
        super().__init__(
            f"Prompt ({prompt_tokens}) plus output budget ({max_tokens}) "
            f"exceeds context limit ({max_context})"
        )


def token_budget(prompt_tokens: int, max_tokens: int, max_context: int) -> dict:
    for name, value, minimum in (("prompt_tokens", prompt_tokens, 0),
                                  ("max_tokens", max_tokens, 1),
                                  ("max_context", max_context, 1)):
        if type(value) is not int or value < minimum:
            raise ValueError(f"Invalid {name} in context budget")
    total = prompt_tokens + max_tokens
    return {"prompt_tokens": prompt_tokens, "max_tokens": max_tokens,
            "max_context": max_context, "total_tokens": total,
            "remaining_tokens": max(0, max_context - total),
            "excess_tokens": max(0, total - max_context), "fits": total <= max_context}
