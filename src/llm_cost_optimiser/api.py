"""Serves a precomputed search result. Searches cost money (real mode), so they
run offline via the CLI and the API only reads results/front.json."""

from __future__ import annotations

import json
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse

from .optimise import recommend

STATIC = Path(__file__).resolve().parent / "static"
RESULTS = Path(os.environ.get("RESULTS_PATH", "results/front.json"))

app = FastAPI(title="LLM Cost Optimiser", version="0.1.0")


def _load() -> dict:
    if not RESULTS.exists():
        raise HTTPException(404, "No results yet. Run: python -m llm_cost_optimiser.cli optimise")
    return json.loads(RESULTS.read_text())


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/front")
def front() -> dict:
    return _load()


@app.get("/recommend")
def recommend_endpoint(
    max_cost_per_1k: float | None = Query(None, ge=0),
    min_quality: float | None = Query(None, ge=0, le=1),
    max_latency: float | None = Query(None, ge=0),
) -> dict:
    data = _load()
    pick = recommend(data["front"], max_cost_per_1k, min_quality, max_latency)
    if pick is None:
        return {"recommendation": None, "reason": "No configuration on the Pareto front meets all constraints."}
    return {"recommendation": pick}
