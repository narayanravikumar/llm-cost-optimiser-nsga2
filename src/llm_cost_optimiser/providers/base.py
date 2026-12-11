from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class Completion:
    text: str
    input_tokens: int
    output_tokens: int
    latency_s: float


class Provider(Protocol):
    """Strategy interface: every model vendor is called the same way."""

    name: str

    def complete(self, model: str, prompt: str, temperature: float, max_tokens: int, seed: int = 0) -> Completion: ...
