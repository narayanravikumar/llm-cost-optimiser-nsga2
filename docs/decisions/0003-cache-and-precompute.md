# ADR 0003: Cache every evaluation and precompute results

**Status:** accepted

## Context
Evaluations are the expensive part. NSGA-II revisits configurations across generations, re runs happen when prices change, and a public web app must never trigger paid API calls.

## Decision
- Cache each configuration's metrics on disk, keyed by its full configuration. Separate caches for mock and real modes.
- The search writes `results/front.json`; the API only reads it.
- An offline mock provider simulates models deterministically, so tests, CI and the demo app run without keys.

## Consequences
- A second search only pays for configurations it has not seen.
- If prices change, costs must be recomputed. Token counts are stable, so a future improvement is to cache tokens rather than cost and recompute cost from the price table.
- Mock results must never be reported as real: the CLI and the web app label them clearly.

**Cost line:** re runs after small changes cost close to zero; the deployed app has no per request model cost.
