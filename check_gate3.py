"""Run Gate 3 over the stored narratives. No LLM calls, changes nothing."""
import json

from src.agent.numeric_check import check_numbers

cases = json.load(open("frontend/public/data/cases.json", encoding="utf-8"))
with_text = [c for c in cases if c.get("narrative")]
flagged = verified_flagged = 0

for c in with_text:
    txs = [{"timestamp": t["date"], "amount": t["amount"],
            "reason": None if t["flaggedBy"] == "Model score only" else t["flaggedBy"]}
           for t in c["transactions"]]
    problems = check_numbers(c["narrative"], txs)
    if problems:
        flagged += 1
        verified = c["status"] == "ESCALATED_WITH_VERIFIED_NARRATIVE"
        verified_flagged += verified
        print(f"{c['alertId']} {'VERIFIED' if verified else 'already failed'}: {'; '.join(problems)}")

print(f"\nNarratives checked: {len(with_text)} | flagged: {flagged} | "
      f"of which previously verified: {verified_flagged}")