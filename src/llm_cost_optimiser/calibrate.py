"""Judge calibration: how often does the judge agree with a human?

Label a sample of outputs yourself (data/human_labels.jsonl), run the judge on
the same outputs, and report raw agreement and Cohen's kappa (agreement beyond
chance). Only trust the judge for optimisation once kappa is acceptable for
the decision (0.6 to 0.8 is substantial, above 0.8 is near perfect).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .config import Item
from .judge import Judge


@dataclass(frozen=True)
class Calibration:
    n: int
    agreement: float
    kappa: float
    true_pass: int  # judge PASS, human PASS
    false_pass: int  # judge PASS, human FAIL  (judge too lenient)
    false_fail: int  # judge FAIL, human PASS  (judge too strict)
    true_fail: int


def cohens_kappa(a: list[bool], b: list[bool]) -> float:
    n = len(a)
    if n == 0:
        raise ValueError("no labels")
    po = sum(x == y for x, y in zip(a, b, strict=True)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def calibrate(judge: Judge, rows: list[dict]) -> Calibration:
    """rows: {"id", "text", "answer", "human_pass"}"""
    human, machine = [], []
    for r in rows:
        item = Item(id=r["id"], text=r["text"], label=r.get("label", ""))
        human.append(bool(r["human_pass"]))
        machine.append(judge.passes(item, r["answer"]))
    tp = sum(m and h for m, h in zip(machine, human, strict=True))
    fp = sum(m and not h for m, h in zip(machine, human, strict=True))
    fn = sum((not m) and h for m, h in zip(machine, human, strict=True))
    tn = sum((not m) and (not h) for m, h in zip(machine, human, strict=True))
    return Calibration(
        n=len(rows),
        agreement=(tp + tn) / len(rows),
        kappa=cohens_kappa(machine, human),
        true_pass=tp,
        false_pass=fp,
        false_fail=fn,
        true_fail=tn,
    )


def load_human_labels(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
