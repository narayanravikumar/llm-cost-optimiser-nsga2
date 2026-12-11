"""Thin wrappers over vendor SDKs. Each SDK is imported lazily so you only
need the packages and API keys for the providers you actually use:

    OPENAI_API_KEY      pip install openai
    ANTHROPIC_API_KEY   pip install anthropic
    GEMINI_API_KEY      pip install google-genai
"""

from __future__ import annotations

import time

from .base import Completion


class OpenAIProvider:
    name = "openai"

    def __init__(self) -> None:
        from openai import OpenAI

        self.client = OpenAI()

    def complete(self, model: str, prompt: str, temperature: float, max_tokens: int, seed: int = 0) -> Completion:
        t0 = time.perf_counter()
        # GPT-5 family models are reasoning models: they take
        # max_completion_tokens (which also covers hidden reasoning tokens) and
        # only the default temperature. Older chat models accept both settings.
        kwargs: dict = {"model": model, "messages": [{"role": "user", "content": prompt}], "seed": seed}
        if model.startswith("gpt-5"):
            kwargs["max_completion_tokens"] = max(max_tokens, 256)
            kwargs["reasoning_effort"] = "minimal"
        else:
            kwargs["max_tokens"] = max_tokens
            kwargs["temperature"] = temperature
        r = self.client.chat.completions.create(**kwargs)
        latency = time.perf_counter() - t0
        usage = r.usage
        return Completion(
            text=r.choices[0].message.content or "",
            input_tokens=usage.prompt_tokens if usage else 0,
            output_tokens=usage.completion_tokens if usage else 0,
            latency_s=latency,
        )


class AnthropicProvider:
    name = "anthropic"

    def __init__(self) -> None:
        from anthropic import Anthropic

        self.client = Anthropic()

    def complete(self, model: str, prompt: str, temperature: float, max_tokens: int, seed: int = 0) -> Completion:
        t0 = time.perf_counter()
        # Current Anthropic models use their default sampling, so the
        # temperature dimension has no effect on them (it does on others).
        r = self.client.messages.create(
            model=model,
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        latency = time.perf_counter() - t0
        text = "".join(getattr(block, "text", "") for block in r.content)
        return Completion(
            text=text, input_tokens=r.usage.input_tokens, output_tokens=r.usage.output_tokens, latency_s=latency
        )


class GeminiProvider:
    name = "gemini"

    def __init__(self) -> None:
        from google import genai

        self.client = genai.Client()

    def complete(self, model: str, prompt: str, temperature: float, max_tokens: int, seed: int = 0) -> Completion:
        from google.genai import types

        t0 = time.perf_counter()
        r = self.client.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=temperature, max_output_tokens=max_tokens, seed=seed),
        )
        latency = time.perf_counter() - t0
        meta = r.usage_metadata
        return Completion(
            text=r.text or "",
            input_tokens=(meta.prompt_token_count or 0) if meta else 0,
            output_tokens=(meta.candidates_token_count or 0) if meta else 0,
            latency_s=latency,
        )
