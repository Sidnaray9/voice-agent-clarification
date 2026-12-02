"""Score the clarification policy on the hand-written test utterances.

Each utterance starts a fresh dialogue. The predicted label is the dialogue
manager's move (follow_up / explicit / implicit / none), so no LLM is needed.

    python scripts/evaluate_clarification.py
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from voice_agent import DialogueManager  # noqa: E402


def run(cases):
    rows = []
    for case in cases:
        dm = DialogueManager()
        result = dm.handle(case["user"])
        rows.append({**case, "predicted": result.move.kind,
                     "slot": result.move.slot, "confidence": result.move.confidence,
                     "reply": result.response,
                     "match": result.move.kind in case["expected"].split(" or ")})
    return rows


def main():
    cases = json.loads((ROOT / "eval" / "clarification_cases.json").read_text())
    stress = json.loads((ROOT / "eval" / "stress_cases.json").read_text())
    rows, stress_rows = run(cases), run(stress)

    correct = sum(r["match"] for r in rows)
    by_group = defaultdict(list)
    for r in rows:
        by_group[r["group"]].append(r["match"])
    confusion = Counter((r["expected"], r["predicted"]) for r in rows)

    lines = [f"Clarification move accuracy: {correct}/{len(rows)} ({correct / len(rows):.3f})", ""]
    lines += [f"  {g:<18} {sum(v)}/{len(v)}" for g, v in by_group.items()]
    lines += ["", "Confusion (expected -> predicted):"]
    lines += [f"  {e:<10} -> {p:<10} {n}" for (e, p), n in sorted(confusion.items())]
    lines += ["", "Per case:"]
    for r in rows:
        flag = "ok  " if r["match"] else "MISS"
        lines.append(f"  {flag} {r['id']:<3} {r['user']!r:<48} expected={r['expected']:<9} "
                     f"predicted={r['predicted']:<9} conf={r['confidence']}")
    lines += ["", "Stress cases (not scored):"]
    for r in stress_rows:
        lines.append(f"  {r['id']:<3} {r['user']!r:<48} expected={r['expected']:<22} "
                     f"predicted={r['predicted']}")
    report = "\n".join(lines)
    print(report)

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    (out / "clarification_eval.txt").write_text(report + "\n")
    (out / "clarification_eval.json").write_text(json.dumps(
        {"accuracy": correct / len(rows), "correct": correct, "n": len(rows),
         "cases": rows, "stress_cases": stress_rows}, indent=2) + "\n")


if __name__ == "__main__":
    main()
