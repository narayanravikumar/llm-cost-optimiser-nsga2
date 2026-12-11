"""Quality scoring.

For classification the exact label check is the ground truth. The LLM judge
exists for tasks with free text answers (or fuzzy labels), and must be
calibrated against human labels before its scores are trusted: see
calibrate.py.
"""

from __future__ import annotations

from typing import Protocol

from .config import Item
from .providers import Provider


class Judge(Protocol):
    def passes(self, item: Item, answer: str) -> bool: ...


class ExactLabelJudge:
    """Deterministic: the answer must equal the gold label."""

    def passes(self, item: Item, answer: str) -> bool:
        return answer.strip().lower() == item.label


JUDGE_PROMPT = """You are grading a complaint classifier.

Complaint: {text}
Predicted category: {answer}

Rubric: PASS if the predicted category is the most appropriate single category
for the main problem in the complaint, using these definitions:
{definitions}
Otherwise FAIL. Reply with exactly PASS or FAIL."""


class LLMJudge:
    """LLM as a judge. Uses the item text only (not the gold label), so it can
    grade outputs where no gold label exists."""

    def __init__(self, provider: Provider, model: str):
        self.provider = provider
        self.model = model

    def passes(self, item: Item, answer: str) -> bool:
        from .prompts import DEFINITIONS

        prompt = JUDGE_PROMPT.format(text=item.text, answer=answer or "(none)", definitions=DEFINITIONS)
        out = self.provider.complete(self.model, prompt, temperature=0.0, max_tokens=4)
        return out.text.strip().upper().startswith("PASS")
