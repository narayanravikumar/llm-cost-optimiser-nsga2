"""Offline provider that simulates models so the optimiser, tests and CI run
without API keys or cost. Behaviour is deterministic for a given input.

It reads the correct label from the prompt's hidden marker only to simulate a
model of a given skill. Never use it to report real results.
"""

from __future__ import annotations

import hashlib
import re

from .base import Completion

LABEL_MARKER = re.compile(r"<!--gold:([a-z_]+)-->")


def _unit(*parts: object) -> float:
    h = hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()
    return int(h[:12], 16) / float(16**12)


class MockProvider:
    name = "mock"

    def __init__(self, skills: dict[str, dict], labels: list[str]):
        self.skills = skills
        self.labels = labels

    def complete(self, model: str, prompt: str, temperature: float, max_tokens: int, seed: int = 0) -> Completion:
        spec = self.skills[model]
        gold_match = LABEL_MARKER.search(prompt)
        gold = gold_match.group(1) if gold_match else self.labels[0]
        clean = LABEL_MARKER.sub("", prompt)

        # Simulated effects: examples help, temperature hurts slightly, very
        # small output budgets truncate some answers.
        n_examples = clean.count("Complaint:") - 1
        p = spec["skill"] + 0.012 * min(n_examples, 6) - 0.06 * temperature
        if max_tokens < 8:
            p -= 0.25
        p = max(0.0, min(0.99, p))

        # Errors are mostly tied to the item (hard complaints stay hard), with
        # extra sample to sample variation only when temperature > 0. So at
        # temperature 0 self consistency voting gains nothing, as in reality.
        noise_weight = min(0.5, temperature)
        sample_seed = seed if temperature > 0 else 0
        use_sample_noise = _unit("mix", model, clean, sample_seed) < noise_weight
        r = _unit(model, clean, sample_seed, "s") if use_sample_noise else _unit(model, clean)
        if r < p:
            answer = gold
        else:
            others = [label for label in self.labels if label != gold]
            answer = others[int(_unit("wrong", model, clean, sample_seed) * len(others))]

        input_tokens = max(1, len(clean) // 4)
        output_tokens = min(max_tokens, 3 + int(_unit("len", clean) * 4))
        latency = spec["latency_base"] + 0.00012 * input_tokens + 0.01 * output_tokens
        latency *= 0.85 + 0.3 * _unit("lat", model, clean, seed, temperature)
        return Completion(text=answer, input_tokens=input_tokens, output_tokens=output_tokens, latency_s=latency)
