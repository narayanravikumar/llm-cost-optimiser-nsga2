# LLM Cost Optimiser

Teams usually pick an LLM configuration by habit: the best model, a long few shot prompt, temperature 0. That is often several times more expensive than it needs to be at the same quality. This project treats the choice as a **multi objective optimisation problem**. It searches over models, prompt variants, temperature, output budget and self consistency voting with **NSGA-II**, and returns the **Pareto front** of cost, latency and quality, so a stakeholder can pick the trade off that fits their budget.

The example task is classifying customer complaints into six financial product categories, measured on a 48 item labelled evaluation set.

## What it does

1. **Defines the search space.** 6 models x 4 prompt variants x 3 temperatures x 3 output budgets x 3 self consistency sample counts = **648 configurations**.
2. **Measures each configuration** on the evaluation set:
   - cost per 1,000 items (from real token usage and the price table),
   - p50 latency,
   - quality (accuracy against gold labels).
3. **Searches with NSGA-II** (pymoo). It evaluates only a fraction of the space, and every evaluation is cached so nothing is paid for twice.
4. **Builds the Pareto front** from every configuration evaluated and reports its hypervolume.
5. **Reports the saving:** the cheapest configuration that matches the baseline's quality, and the cost saving versus the baseline.
6. **Serves the result** as a small web app: a cost versus quality chart, the front as a table, and a "recommend a configuration for my constraints" form.

### Judge calibration

For tasks without a single correct label, quality comes from an LLM as a judge. A judge is only useful if it agrees with a human, so `calibrate` compares the judge with your own labels and reports agreement and **Cohen's kappa**. Only trust the judge once kappa is acceptable.

## Offline mode versus real mode

- `--mode mock` uses a deterministic simulator. Everything (search, tests, CI, the web app) runs with no API keys and no cost. **Simulated numbers are not results.** The web app shows a banner when it is displaying them.
- `--mode real` calls OpenAI, Anthropic and Gemini with your keys. These are the numbers to report.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# 1. Offline search (free, simulated)
python -m llm_cost_optimiser.cli optimise --mode mock

# 2. Real search (costs money: start small)
pip install -e ".[providers]"
export OPENAI_API_KEY=... ANTHROPIC_API_KEY=... GEMINI_API_KEY=...
# First enter current prices and model ids in config/models.yaml and set price_verified: true
python -m llm_cost_optimiser.cli optimise --mode real --limit 24 --pop 12 --gens 6

# 3. Judge calibration against your own labels
#    Label outputs yourself in data/human_labels.jsonl (see the sample file)
python -m llm_cost_optimiser.cli calibrate --mode real --labels data/human_labels.jsonl --judge-model gpt-5.4-mini

# 4. Web app on http://localhost:8080
uvicorn llm_cost_optimiser.api:app --port 8080
```

### Estimating real run cost
Roughly: configurations evaluated x items x average samples x tokens per call x price. Start with `--limit 24 --pop 12 --gens 6`, check the cost in the output, then scale up. The cache (`results/cache_real.json`) means a second run only pays for new configurations.

## Results

Fill this in from your real run (`results/front.json`):

| | Value |
|---|---|
| Configurations in search space | 648 |
| Configurations evaluated by NSGA-II | [N] |
| Baseline (Claude Sonnet, 6 shot, t=0) quality | [X]% |
| Cheapest configuration at baseline quality | [model, prompt, settings] |
| **Cost saving at equal quality** | **[X]%** |
| Judge agreement with human labels (kappa) | [X] |

## Deploy to Cloud Run

The API serves a precomputed `results/front.json`. Searches run offline because they cost money.

```bash
python -m llm_cost_optimiser.cli optimise --mode real   # produces results/front.json
gcloud run deploy llm-cost-optimiser --source . --region europe-west2 --allow-unauthenticated
```

## Project layout

```
src/llm_cost_optimiser/
  providers/   Strategy pattern: one interface, OpenAI, Anthropic, Gemini and a mock
  prompts.py   Prompt variants, from zero shot to 6 shot
  evaluator.py Runs a configuration, measures cost, latency and quality, caches results
  judge.py     Exact label judge and LLM as a judge
  calibrate.py Agreement and Cohen's kappa against human labels
  optimise.py  NSGA-II search, Pareto front, hypervolume, savings, recommendation
  api.py       FastAPI app and web UI
config/models.yaml  Models, prices (verify before use), baseline
data/               Evaluation set (synthetic complaints) and sample human labels
docs/               PRD lite and architecture decision records
```

## Tests and quality

```bash
pytest && ruff check src tests && mypy src
```

## Decisions

- [ADR 0001: NSGA-II instead of grid search](docs/decisions/0001-nsga2-over-grid-search.md)
- [ADR 0002: Exact labels first, a calibrated judge only where needed](docs/decisions/0002-quality-scoring.md)
- [ADR 0003: Cache every evaluation and precompute results](docs/decisions/0003-cache-and-precompute.md)

## Limitations

- 48 items is enough to separate configurations roughly, not to resolve differences of a point or two. Report confidence intervals before acting on small gaps.
- The evaluation set is synthetic. For a client, build it from their real (redacted) data.
- Prices in `config/models.yaml` go stale. Verify them on each provider's pricing page.


