"""Prompt variants, from cheapest (fewest tokens) to most guided."""

from __future__ import annotations

from .config import LABELS, Item

DEFINITIONS = """Categories:
- credit_card: card charges, interest, fees, card disputes
- mortgage: home loans, mortgage payments, escrow, foreclosure
- bank_account: current or savings accounts, overdrafts, deposits, transfers
- personal_loan: unsecured loans, car loans, payday loans
- debt_collection: collectors, debt letters or calls, debts not owed
- credit_report: credit reports, scores, incorrect information on a report"""

EXAMPLES = [
    ("I was charged an annual fee on my card that I was told would be waived.", "credit_card"),
    ("My escrow payment went up by 300 dollars with no explanation from the lender.", "mortgage"),
    ("The bank closed my savings account and has not returned my balance.", "bank_account"),
    ("A collector keeps calling my workplace about a debt I already paid.", "debt_collection"),
    ("There is a late payment on my credit report that is not mine.", "credit_report"),
    ("The car loan company added fees that were not in my contract.", "personal_loan"),
]

INSTRUCTION = (
    "Classify the customer complaint into exactly one category. "
    f"Reply with only the category name, one of: {', '.join(LABELS)}."
)

PROMPTS = ["zero_shot", "zero_shot_definitions", "few_shot_3", "few_shot_6"]


def render(variant: str, item: Item, include_gold_marker: bool = False) -> str:
    parts = [INSTRUCTION]
    if variant in ("zero_shot_definitions", "few_shot_3", "few_shot_6"):
        parts.append(DEFINITIONS)
    n = {"few_shot_3": 3, "few_shot_6": 6}.get(variant, 0)
    for text, label in EXAMPLES[:n]:
        parts.append(f"Complaint: {text}\nCategory: {label}")
    parts.append(f"Complaint: {item.text}\nCategory:")
    prompt = "\n\n".join(parts)
    if include_gold_marker:
        # Only the offline mock provider reads this, to simulate a model.
        prompt += f"<!--gold:{item.label}-->"
    return prompt


def parse_label(text: str) -> str | None:
    t = text.strip().lower()
    for label in sorted(LABELS, key=len, reverse=True):
        if label in t:
            return label
    return None
