# ADR 0002: Exact labels first, a calibrated judge only where needed

**Status:** accepted

## Context
Quality is one of the three objectives, so every evaluation needs a quality score. LLM as a judge is flexible but costs money, adds latency and can be biased (towards longer answers, towards its own model family).

## Decision
- For tasks with a gold label (this classification task), score with an **exact label match**: free, deterministic and unbiased.
- For free text tasks, use an **LLM judge** with an explicit rubric, and only after **calibration**: label at least 50 outputs by hand, run the judge on the same outputs, and require Cohen's kappa of at least 0.6 (substantial agreement). The calibration report also shows whether the judge is too lenient (false passes) or too strict (false fails).
- The judge sees the input and the answer, never the gold label, so it can grade outputs where no gold label exists.

## Consequences
- The headline numbers for this task carry no judge uncertainty.
- Extending to free text tasks needs a calibration step before results are reported.

**Cost line:** exact match costs nothing; a judge adds one cheap model call per item per configuration, so it roughly doubles the search's call count.
