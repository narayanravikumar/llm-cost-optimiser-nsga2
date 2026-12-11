"""Multi objective search over LLM configurations with NSGA-II.

Decision variables (all integer indices):
    model, prompt variant, temperature, max output tokens, self consistency samples
Objectives (all minimised):
    cost per 1k items, p50 latency, 1 - quality
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.problem import ElementwiseProblem
from pymoo.indicators.hv import HV
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.repair.rounding import RoundingRepair
from pymoo.operators.sampling.rnd import IntegerRandomSampling
from pymoo.optimize import minimize

from .config import MAX_TOKENS, SAMPLES, TEMPERATURES, ModelSpec, RunConfig
from .evaluator import Evaluator
from .prompts import PROMPTS


class SearchSpace:
    def __init__(self, models: list[ModelSpec]):
        self.models = [m.id for m in models]
        self.dims: list[Sequence[object]] = [self.models, PROMPTS, TEMPERATURES, MAX_TOKENS, SAMPLES]

    @property
    def size(self) -> int:
        return int(np.prod([len(d) for d in self.dims]))

    def decode(self, x: np.ndarray) -> RunConfig:
        i = [int(round(v)) for v in x]
        return RunConfig(
            model=self.models[i[0]],
            prompt=PROMPTS[i[1]],
            temperature=TEMPERATURES[i[2]],
            max_tokens=MAX_TOKENS[i[3]],
            samples=SAMPLES[i[4]],
        )


class LLMConfigProblem(ElementwiseProblem):
    def __init__(self, space: SearchSpace, evaluator: Evaluator):
        self.space = space
        self.evaluator = evaluator
        super().__init__(
            n_var=len(space.dims),
            n_obj=3,
            xl=np.zeros(len(space.dims)),
            xu=np.array([len(d) - 1 for d in space.dims]),
            vtype=int,
        )

    def _evaluate(self, x, out, *args, **kwargs):
        m = self.evaluator.evaluate(self.space.decode(x))
        out["F"] = [m.cost_per_1k, m.latency_p50, 1.0 - m.quality]


def pareto_mask(f: np.ndarray) -> np.ndarray:
    """True for rows of f (minimisation) that no other row dominates."""
    n = len(f)
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        dominated = np.all(f <= f[i], axis=1) & np.any(f < f[i], axis=1)
        if dominated.any():
            keep[i] = False
    return keep


def run_search(
    space: SearchSpace, evaluator: Evaluator, pop_size: int = 24, generations: int = 12, seed: int = 1
) -> dict:
    problem = LLMConfigProblem(space, evaluator)
    algorithm = NSGA2(
        pop_size=pop_size,
        sampling=IntegerRandomSampling(),
        crossover=SBX(prob=0.9, eta=15, vtype=float, repair=RoundingRepair()),
        mutation=PM(eta=20, vtype=float, repair=RoundingRepair()),
        eliminate_duplicates=True,
    )
    minimize(problem, algorithm, ("n_gen", generations), seed=seed, verbose=False)

    # Every configuration evaluated during the search is in the cache: build
    # the final front from all of them, not just the last population.
    evaluated = []
    for key, m in evaluator.cache.items():
        model, prompt, temp, mt, k = key.split("|")
        cfg = RunConfig(model, prompt, float(temp), int(mt), int(k))
        if cfg.model in space.models:
            evaluated.append((cfg, m))
    f = np.array([[m["cost_per_1k"], m["latency_p50"], 1 - m["quality"]] for _, m in evaluated])
    mask = pareto_mask(f)

    # Hypervolume on normalised objectives: one number for "how good is this front".
    lo, hi = f.min(axis=0), f.max(axis=0)
    span = np.where(hi - lo > 0, hi - lo, 1.0)
    hv = HV(ref_point=np.full(3, 1.1))((f[mask] - lo) / span)

    front = [{"config": cfg.__dict__, "metrics": m} for (cfg, m), keep in zip(evaluated, mask, strict=True) if keep]
    front = _dedupe(front)
    front.sort(key=lambda r: (r["metrics"]["cost_per_1k"], -r["metrics"]["quality"]))
    return {
        "search_space_size": space.size,
        "configs_evaluated": len(evaluated),
        "llm_calls": evaluator.calls,
        "hypervolume": float(hv),
        "front": front,
    }


def _dedupe(front: list[dict]) -> list[dict]:
    """Configurations with identical metrics (e.g. a larger max_tokens that is
    never used) are reported once, keeping the simplest: lowest temperature,
    fewest samples, smallest output budget."""
    best: dict[tuple, dict] = {}
    for r in front:
        m, c = r["metrics"], r["config"]
        key = (round(m["cost_per_1k"], 8), round(m["latency_p50"], 6), round(m["quality"], 6))
        rank = (c["temperature"], c["samples"], c["max_tokens"])
        cur = best.get(key)
        if cur is None or rank < (cur["config"]["temperature"], cur["config"]["samples"], cur["config"]["max_tokens"]):
            best[key] = r
    return list(best.values())


def savings_vs_baseline(front: list[dict], baseline: dict, tolerance: float = 0.0) -> dict | None:
    """Cheapest front configuration whose quality is within `tolerance` of the
    baseline's quality."""
    target = baseline["quality"] - tolerance
    ok = [r for r in front if r["metrics"]["quality"] >= target]
    if not ok:
        return None
    best = min(ok, key=lambda r: r["metrics"]["cost_per_1k"])
    saving = 1 - best["metrics"]["cost_per_1k"] / baseline["cost_per_1k"]
    return {"config": best["config"], "metrics": best["metrics"], "cost_saving": saving}


def recommend(front: list[dict], max_cost_per_1k: float | None, min_quality: float | None, max_latency: float | None):
    ok = [
        r
        for r in front
        if (max_cost_per_1k is None or r["metrics"]["cost_per_1k"] <= max_cost_per_1k)
        and (min_quality is None or r["metrics"]["quality"] >= min_quality)
        and (max_latency is None or r["metrics"]["latency_p50"] <= max_latency)
    ]
    if not ok:
        return None
    return max(ok, key=lambda r: (r["metrics"]["quality"], -r["metrics"]["cost_per_1k"]))
