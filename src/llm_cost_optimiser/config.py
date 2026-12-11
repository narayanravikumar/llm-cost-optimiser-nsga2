from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import yaml

LABELS = ["credit_card", "mortgage", "bank_account", "personal_loan", "debt_collection", "credit_report"]

TEMPERATURES = [0.0, 0.3, 0.7]
MAX_TOKENS = [6, 16, 64]
SAMPLES = [1, 3, 5]  # self consistency: majority vote over k samples


@dataclass(frozen=True)
class ModelSpec:
    id: str
    provider: str
    input_per_1m: float
    output_per_1m: float
    mock: dict
    price_verified: bool = False

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        return (input_tokens * self.input_per_1m + output_tokens * self.output_per_1m) / 1_000_000


@dataclass(frozen=True)
class Item:
    id: str
    text: str
    label: str


@dataclass(frozen=True)
class RunConfig:
    model: str
    prompt: str
    temperature: float
    max_tokens: int
    samples: int

    def key(self) -> str:
        return f"{self.model}|{self.prompt}|{self.temperature}|{self.max_tokens}|{self.samples}"


def load_models(path: str | Path = "config/models.yaml") -> tuple[list[ModelSpec], RunConfig]:
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    models = [ModelSpec(**m) for m in raw["models"]]
    baseline = RunConfig(**raw["baseline"])
    return models, baseline


def load_items(path: str | Path = "data/eval_set.jsonl") -> list[Item]:
    items = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                if d["label"] not in LABELS:
                    raise ValueError(f"unknown label {d['label']} in item {d['id']}")
                items.append(Item(**d))
    return items
