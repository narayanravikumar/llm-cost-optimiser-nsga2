"""Runs one configuration over the evaluation set and measures the three
objectives: cost per 1,000 items (USD), p50 latency (seconds), quality (0..1).
Results are cached on disk so repeated searches never pay twice."""

from __future__ import annotations

import json
import statistics
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

from .config import Item, ModelSpec, RunConfig
from .judge import Judge
from .prompts import parse_label, render
from .providers import Provider


@dataclass(frozen=True)
class Metrics:
    cost_per_1k: float
    latency_p50: float
    quality: float
    n_items: int


class Evaluator:
    def __init__(
        self,
        models: list[ModelSpec],
        providers: dict[str, Provider],
        items: list[Item],
        judge: Judge,
        mock: bool,
        cache_path: str | Path | None = "results/cache.json",
        workers: int = 8,
    ):
        self.models = {m.id: m for m in models}
        self.providers = providers
        self.items = items
        self.judge = judge
        self.mock = mock
        self.workers = workers
        self.cache_path = Path(cache_path) if cache_path else None
        self.cache: dict[str, dict] = {}
        if self.cache_path and self.cache_path.exists():
            self.cache = json.loads(self.cache_path.read_text())
        self.calls = 0

    def _one(self, cfg: RunConfig, item: Item) -> tuple[float, float, bool]:
        spec = self.models[cfg.model]
        provider = self.providers[spec.provider]
        prompt = render(cfg.prompt, item, include_gold_marker=self.mock)
        votes: list[str] = []
        cost = 0.0
        latencies = []
        for s in range(cfg.samples):
            c = provider.complete(cfg.model, prompt, cfg.temperature, cfg.max_tokens, seed=s)
            self.calls += 1
            cost += spec.cost(c.input_tokens, c.output_tokens)
            latencies.append(c.latency_s)
            label = parse_label(c.text)
            if label:
                votes.append(label)
        # Samples run in parallel in production, so latency is the slowest one.
        latency = max(latencies)
        answer = Counter(votes).most_common(1)[0][0] if votes else ""
        return cost, latency, self.judge.passes(item, answer)

    def evaluate(self, cfg: RunConfig) -> Metrics:
        key = cfg.key()
        if key in self.cache:
            return Metrics(**self.cache[key])
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            rows = list(pool.map(lambda it: self._one(cfg, it), self.items))
        costs, lats, oks = zip(*rows, strict=True)
        m = Metrics(
            cost_per_1k=sum(costs) / len(rows) * 1000,
            latency_p50=statistics.median(lats),
            quality=sum(oks) / len(rows),
            n_items=len(rows),
        )
        self.cache[key] = asdict(m)
        if self.cache_path:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(json.dumps(self.cache, indent=1))
        return m
