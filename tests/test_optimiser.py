import numpy as np
import pytest
from fastapi.testclient import TestClient

from llm_cost_optimiser.calibrate import calibrate, cohens_kappa
from llm_cost_optimiser.config import LABELS, Item, RunConfig, load_items, load_models
from llm_cost_optimiser.evaluator import Evaluator
from llm_cost_optimiser.judge import ExactLabelJudge
from llm_cost_optimiser.optimise import SearchSpace, pareto_mask, recommend, run_search, savings_vs_baseline
from llm_cost_optimiser.prompts import PROMPTS, parse_label, render
from llm_cost_optimiser.providers import build_providers


@pytest.fixture(scope="module")
def setup():
    models, baseline = load_models("config/models.yaml")
    items = load_items("data/eval_set.jsonl")[:16]
    providers = build_providers("mock", models, LABELS)
    ev = Evaluator(models, providers, items, ExactLabelJudge(), mock=True, cache_path=None)
    return models, baseline, ev


def test_dataset_is_balanced_and_valid():
    items = load_items("data/eval_set.jsonl")
    assert len(items) == 48
    assert {i.label for i in items} == set(LABELS)


def test_prompts_grow_with_guidance():
    item = Item("x", "My card was charged twice.", "credit_card")
    lengths = [len(render(p, item)) for p in PROMPTS]
    assert lengths == sorted(lengths)
    assert "<!--gold" not in render("zero_shot", item)


def test_parse_label():
    assert parse_label(" Credit_Card\n") == "credit_card"
    assert parse_label("Category: debt_collection.") == "debt_collection"
    assert parse_label("no idea") is None


def test_mock_is_deterministic(setup):
    _, baseline, ev = setup
    a = ev.evaluate(baseline)
    ev.cache.clear()
    b = ev.evaluate(baseline)
    assert a == b
    assert 0 <= a.quality <= 1 and a.cost_per_1k > 0


def test_temperature_zero_voting_adds_cost_not_quality(setup):
    _, _, ev = setup
    one = ev.evaluate(RunConfig("gpt-5.4-mini", "zero_shot", 0.0, 16, 1))
    five = ev.evaluate(RunConfig("gpt-5.4-mini", "zero_shot", 0.0, 16, 5))
    assert five.quality == one.quality
    assert five.cost_per_1k == pytest.approx(one.cost_per_1k * 5)


def test_pareto_mask():
    f = np.array([[1, 1, 1], [2, 2, 2], [0.5, 3, 1], [1, 1, 1]])
    mask = pareto_mask(f)
    assert list(mask) == [True, False, True, True]


def test_search_returns_non_dominated_front(setup):
    models, baseline, ev = setup
    res = run_search(SearchSpace(models), ev, pop_size=8, generations=3)
    assert res["configs_evaluated"] < res["search_space_size"]
    f = np.array(
        [[r["metrics"]["cost_per_1k"], r["metrics"]["latency_p50"], 1 - r["metrics"]["quality"]] for r in res["front"]]
    )
    assert pareto_mask(f).all()
    base = ev.evaluate(baseline).__dict__
    s = savings_vs_baseline(res["front"], base, tolerance=0.2)
    assert s is None or s["cost_saving"] < 1


def test_recommend_respects_constraints():
    front = [
        {"config": {"model": "a"}, "metrics": {"cost_per_1k": 1, "latency_p50": 1, "quality": 0.8}},
        {"config": {"model": "b"}, "metrics": {"cost_per_1k": 5, "latency_p50": 2, "quality": 0.95}},
    ]
    assert recommend(front, 2, None, None)["config"]["model"] == "a"
    assert recommend(front, None, 0.9, None)["config"]["model"] == "b"
    assert recommend(front, 2, 0.9, None) is None


def test_kappa():
    assert cohens_kappa([True, False, True, False], [True, False, True, False]) == 1
    assert cohens_kappa([True, True, False, False], [True, False, True, False]) == pytest.approx(0)


def test_calibration_on_sample_labels():
    import json

    rows = [json.loads(line) for line in open("data/human_labels.sample.jsonl")]
    c = calibrate(ExactLabelJudge(), rows)
    assert c.n == len(rows) and c.agreement == 1.0


def test_api(tmp_path, monkeypatch, setup):
    models, baseline, ev = setup
    res = run_search(SearchSpace(models), ev, pop_size=8, generations=2)
    res["baseline"] = {"config": baseline.__dict__, "metrics": ev.evaluate(baseline).__dict__}
    res["mode"] = "mock"
    path = tmp_path / "front.json"
    path.write_text(__import__("json").dumps(res))
    import llm_cost_optimiser.api as api

    monkeypatch.setattr(api, "RESULTS", path)
    c = TestClient(api.app)
    assert c.get("/front").json()["mode"] == "mock"
    assert "recommendation" in c.get("/recommend?min_quality=0.5").json()
    assert c.get("/").status_code == 200
