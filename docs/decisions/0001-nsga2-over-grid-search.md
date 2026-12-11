# ADR 0001: NSGA-II instead of grid search

**Status:** accepted

## Context
The search space has 648 configurations. Each evaluation runs the full evaluation set (48 items), and self consistency multiplies calls by up to 5. A full grid would need about 648 x 48 x 3 (average samples) = **93,000 calls**. We want the trade off between three objectives, not a single best point.

## Options considered
1. **Grid search.** Complete, but expensive, and the cost grows multiplicatively with each new dimension.
2. **Random search.** Cheaper, but spends most evaluations in poor regions.
3. **Weighted sum + single objective optimiser.** Needs weights up front and misses non convex parts of the front.
4. **NSGA-II.** An evolutionary multi objective algorithm that keeps a diverse set of non dominated solutions and converges towards the front.

## Decision
Use NSGA-II (pymoo) with integer encoding: SBX crossover and polynomial mutation with rounding repair, population 24, 12 generations. Build the final front from every configuration evaluated, not just the last population.

## Consequences
- In the simulated run, NSGA-II evaluated about 175 of 648 configurations (roughly a quarter of the grid's cost) and recovered a front spanning the cheap, balanced and high quality regions.
- Results depend on the random seed; the seed is fixed and recorded.
- Small search spaces (under about 100 configurations) are cheaper to grid search; this decision is revisited if the space shrinks.

**Cost line:** about 25 to 30% of the calls a full grid would need, for a front with no meaningful gaps in the simulated run. Confirm on the real run.
