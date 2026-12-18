"""Gate 3: deterministic check of dates, dollar amounts, durations and totals in a narrative.

No LLM call. It checks that a figure exists in the evidence, not that it is used in the
right sentence: a real amount attached to the wrong transaction still passes.
"""
from __future__ import annotations

import re
from datetime import date

DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
MONEY_RE = re.compile(r"\$\s?(\d[\d,]*(?:\.\d+)?)")
DURATION_RES = (
    re.compile(r"\bwithin (?:a |an |the )?(\d+)[- ]days?\b", re.I),
    re.compile(r"\b(\d+)-day (?:timeframe|time frame|period|window|span)\b", re.I),
)
COUNT_RE = re.compile(
    r"\b(?:total of|involving|with) (\d+) (?:flagged )?transactions\b(?! in \d)", re.I)  # "6 transactions in 7d" is a rule figure
# Sentences quoting a rule's lookback window ("new counterparties in 30d") are not
# claims about how long the case lasted.
RULE_CONTEXT_RE = re.compile(r"counterpart|sub-threshold|structur|velocity|txns", re.I)


def check_numbers(narrative: str, transactions: list[dict]) -> list[str]:
    """Return a list of problems; an empty list means every checked figure matched."""
    text = re.sub(r"\[[^\[\]]*\]", "", narrative)
    dates = sorted(str(t["timestamp"])[:10] for t in transactions)
    amounts = [float(t["amount"]) for t in transactions]
    allowed = amounts + [sum(amounts)]
    for t in transactions:  # figures quoted inside rule reasons are legitimate too
        allowed += [float(n) for n in re.findall(r"\d+(?:\.\d+)?", t.get("reason") or "")]

    problems = []
    for d in DATE_RE.findall(text):
        if d not in dates:
            problems.append(f"date {d} is not the date of any transaction")

    for raw in MONEY_RE.findall(text):
        value = float(raw.replace(",", ""))
        if not any(abs(value - a) <= 0.011 for a in allowed):
            problems.append(f"amount ${raw} is not a transaction amount, the total, or a rule figure")

    span = (date.fromisoformat(dates[-1]) - date.fromisoformat(dates[0])).days
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        if RULE_CONTEXT_RE.search(sentence):
            continue
        for pattern in DURATION_RES:
            for n in pattern.findall(sentence):
                if span > int(n):
                    problems.append(f"says {n} days but the transactions span {span} days")

    for n in COUNT_RE.findall(text):
        if int(n) != len(transactions):
            problems.append(f"says {n} transactions but the case has {len(transactions)}")
    return list(dict.fromkeys(problems))