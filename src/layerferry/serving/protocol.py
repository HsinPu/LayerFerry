"""HTTP-independent interface implemented by the runtime adapter."""

from collections.abc import Iterator
from threading import Event
from typing import Any, Protocol


class Engine(Protocol):
    model_id: str
    ready: bool

    def generate(
        self, messages: list[dict], options: dict, cancel: Event,
        request_id: str, source: str = "api",
    ) -> Iterator[dict]: ...

    def count_tokens(self, messages: list[dict]) -> int: ...

    def validate_request(self, messages: list[dict], options: dict) -> None: ...

    def status(self) -> dict[str, Any]: ...

    def metrics(self) -> dict[str, Any]: ...

    def about(self) -> dict[str, Any]: ...
