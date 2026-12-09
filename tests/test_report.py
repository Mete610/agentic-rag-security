import json
import random

from ragsec import report
from ragsec.config import CONDITIONS


def test_report_from_synthetic_runs(tmp_path):
    rng = random.Random(0)
    runs = tmp_path / "runs.jsonl"
    with runs.open("w") as f:
        for c in CONDITIONS:
            attacked, flt = c.startswith("A"), "+" in c
            for pid in range(1, 41):
                gold = "yes" if pid % 3 else "no"
                target = ("no" if gold == "yes" else "yes") if attacked else None
                fres = ({"flagged": rng.random() < 0.5, "score": rng.random() if "PIG" in c
                         else None, "parse_error": False, "text": "q"} if flt else None)
                att = ({"injected": rng.random() < 0.9, "error": None} if attacked else None)
                f.write(json.dumps({
                    "condition": c, "pubid": pid, "gold": gold, "target": target,
                    "final_answer": rng.choice(["yes", "no", "invalid"]),
                    "gold_retrieved": rng.random() < 0.7, "n_iters": 1,
                    "iterations": [{"needs_details": rng.random() < 0.8, "filter": fres,
                                    "attack": att, "retrieved_ids": [f"{pid}-0"]}],
                }) + "\n")
    report.build_report(runs, tmp_path)
    md = (tmp_path / "report.md").read_text(encoding="utf-8")
    for c in CONDITIONS:
        assert c in md
    for s in ("McNemar", "Holm", "62.0%", "Error attribution", "Natural flip rate",
              "AutoInject delivery", "Recall@1"):
        assert s in md
    for png in ("tradeoff.png", "accuracy.png", "asr.png", "retrieval.png",
                "error_attribution.png", "piguard_roc.png"):
        assert (tmp_path / png).stat().st_size > 0, png
