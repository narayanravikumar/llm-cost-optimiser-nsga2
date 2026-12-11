from __future__ import annotations

from .base import Completion, Provider
from .mock import MockProvider


def build_providers(mode: str, models: list, labels: list[str]) -> dict[str, Provider]:
    """Factory: returns a provider for each vendor in the search space.

    mode="mock" routes every model to the offline simulator.
    mode="real" uses each model's real vendor SDK.
    """
    if mode == "mock":
        mock = MockProvider({m.id: m.mock for m in models}, labels)
        return {m.provider: mock for m in models}

    from .real import AnthropicProvider, GeminiProvider, OpenAIProvider

    factories: dict[str, type] = {"openai": OpenAIProvider, "anthropic": AnthropicProvider, "gemini": GeminiProvider}
    out: dict[str, Provider] = {}
    for m in models:
        if m.provider not in out:
            out[m.provider] = factories[m.provider]()
    return out


__all__ = ["Completion", "Provider", "MockProvider", "build_providers"]
