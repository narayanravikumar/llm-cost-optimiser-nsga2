# PRD lite: cutting LLM spend without losing quality

## Situation
A financial services operations team runs an LLM to classify incoming customer complaints. It was built quickly on the most capable model with a long few shot prompt. Volume is growing and the monthly bill is now a line item finance asks about.

## Problem
Nobody knows whether a cheaper configuration would be just as good, because testing alternatives by hand is slow and each person tests different things. The real decision has three competing objectives (cost, latency, quality), and the team keeps treating it as one.

## Users
- Operations lead: owns quality and service levels.
- Finance: owns the budget.
- Engineering: owns the pipeline.

## Goals
- Show the full trade off between cost, latency and quality, not one "best" answer.
- Find the cheapest configuration that matches current quality.
- Let a stakeholder state constraints ("under $X per 1,000, at least 95% accurate") and get a configuration.
- Keep the search affordable: evaluate a fraction of the configurations, never pay twice.

## Non goals
- Fine tuning models.
- Live traffic routing (a natural next step once the front is known).

## Success measures
- Cost saving at equal quality, measured on the evaluation set.
- Judge agreement with human labels (kappa) for any judged task.
- Search cost as a share of monthly savings.

## Risks
- Overfitting to a small evaluation set: hold out a test set and confirm the chosen configuration on it.
- Price and model changes: re run the search when either changes. Cached results make re runs cheap.
- Judge bias: calibrate against human labels before relying on judged scores.
