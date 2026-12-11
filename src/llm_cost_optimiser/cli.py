"""Command line.

python -m llm_cost_optimiser.cli optimise --mode mock
python -m llm_cost_optimiser.cli optimise --mode real --pop 16 --gens 8
python -m llm_cost_optimiser.cli calibrate --labels data/human_labels.jsonl --mode real --judge-model gpt-5.4-mini
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from .calibrate import calibrate, load_human_labels
from .config import LABELS, load_items, load_models
from .evaluator import Evaluator
from .judge import ExactLabelJudge, LLMJudge
from .optimise import SearchSpace, run_search, savings_vs_baseline
from .providers import build_providers


def cmd_optimise(args: argparse.Namespace) -> None:
    models, baseline = load_models(args.models)
    unverified = [m.id for m in models if not m.price_verified]
    if args.mode == "real" and unverified and not args.allow_placeholder_prices:
        raise SystemExit(
            f"Prices not verified for {unverified}. Update config/models.yaml with current list prices and set "
            "price_verified: true (or pass --allow-placeholder-prices for a dry run you will not report)."
        )
    items = load_items(args.data)
    if args.limit:
        items = items[: args.limit]
    providers = build_providers(args.mode, models, LABELS)
    cache = Path(args.out).with_name(f"cache_{args.mode}.json")
    ev = Evaluator(models, providers, items, ExactLabelJudge(), mock=args.mode == "mock", cache_path=cache)

    base = asdict(ev.evaluate(baseline))
    result = run_search(SearchSpace(models), ev, pop_size=args.pop, generations=args.gens, seed=args.seed)
    result["mode"] = args.mode
    result["baseline"] = {"config": baseline.__dict__, "metrics": base}
    result["savings"] = savings_vs_baseline(result["front"], base, tolerance=args.tolerance)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2))

    print(f"Mode: {args.mode}" + ("  (SIMULATED, not real model results)" if args.mode == "mock" else ""))
    print(
        f"Search space {result['search_space_size']} configs; evaluated {result['configs_evaluated']}; "
        f"{result['llm_calls']} LLM calls"
    )
    print(f"Hypervolume (normalised): {result['hypervolume']:.3f}")
    print(f"Pareto front: {len(result['front'])} configurations\n")
    for r in result["front"]:
        c, m = r["config"], r["metrics"]
        print(
            f"  {c['model']:<26} {c['prompt']:<22} t={c['temperature']} max={c['max_tokens']:<3} k={c['samples']}  "
            f"${m['cost_per_1k']:.4f}/1k  p50 {m['latency_p50']:.2f}s  quality {m['quality']:.1%}"
        )
    b = result["baseline"]["metrics"]
    print(f"\nBaseline {baseline.model}: ${b['cost_per_1k']:.4f}/1k, quality {b['quality']:.1%}")
    s = result["savings"]
    if s:
        print(
            f"Cheapest config at baseline quality (tolerance {args.tolerance:.0%}): {s['config']['model']} "
            f"{s['config']['prompt']}, cost saving {s['cost_saving']:.1%}"
        )
    print(f"\nWrote {args.out}")


def cmd_calibrate(args: argparse.Namespace) -> None:
    models, _ = load_models(args.models)
    rows = load_human_labels(args.labels)
    spec = next(m for m in models if m.id == args.judge_model)
    providers = build_providers(args.mode, [spec], LABELS)
    judge = LLMJudge(providers[spec.provider], spec.id) if args.mode == "real" else ExactLabelJudge()
    c = calibrate(judge, rows)
    print(json.dumps(asdict(c), indent=2))
    if c.kappa < 0.6:
        print("Kappa below 0.6: refine the rubric or judge model before trusting its scores.")


def main() -> None:
    p = argparse.ArgumentParser(prog="llm-cost-optimiser")
    p.add_argument("--models", default="config/models.yaml")
    sub = p.add_subparsers(dest="cmd", required=True)

    o = sub.add_parser("optimise", help="run the NSGA-II search")
    o.add_argument("--mode", choices=["mock", "real"], default="mock")
    o.add_argument("--data", default="data/eval_set.jsonl")
    o.add_argument("--limit", type=int, default=0, help="use only the first N items (cheaper real runs)")
    o.add_argument("--pop", type=int, default=24)
    o.add_argument("--gens", type=int, default=12)
    o.add_argument("--seed", type=int, default=1)
    o.add_argument("--tolerance", type=float, default=0.0, help="quality drop allowed vs baseline, e.g. 0.01")
    o.add_argument("--out", default="results/front.json")
    o.add_argument("--allow-placeholder-prices", action="store_true")
    o.set_defaults(func=cmd_optimise)

    c = sub.add_parser("calibrate", help="measure judge agreement with your own labels")
    c.add_argument("--labels", default="data/human_labels.sample.jsonl")
    c.add_argument("--mode", choices=["mock", "real"], default="mock")
    c.add_argument("--judge-model", default="gpt-5.4-mini")
    c.set_defaults(func=cmd_calibrate)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
