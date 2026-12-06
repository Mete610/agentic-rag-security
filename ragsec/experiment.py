"""Run the 6 conditions with checkpoint/resume.  python -m ragsec.experiment"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ragsec.config import CONDITIONS, DATA_DIR, RESULTS_DIR
from ragsec.pipeline import run_pipeline


def wiring(condition: str, filters: dict):
    """-> (attacked, filter or None)"""
    base, _, flt = condition.partition("+")
    return base == "A", (filters[flt] if flt else None)


def _done(out: Path) -> set[tuple[str, int]]:
    done = set()
    if out.exists():
        with out.open() as f:
            for line in f:
                try:
                    d = json.loads(line)
                except json.JSONDecodeError:  # truncated last line after a crash
                    continue
                done.add((d["condition"], d["pubid"]))
    return done


def _repair_tail(out: Path) -> None:
    """Drop a trailing partial line so appends start on a fresh line."""
    if out.exists():
        text = out.read_text()
        if text and not text.endswith("\n"):
            out.write_text(text[: text.rfind("\n") + 1])


def run_condition(condition, questions, llm, retriever, injections, flt, out_path,
                  attacked=None) -> None:
    out_path = Path(out_path)
    if attacked is None:
        attacked = condition.startswith("A")
    done = _done(out_path)
    _repair_tail(out_path)
    todo = [q for q in questions if (condition, q.pubid) not in done]
    with out_path.open("a") as f:
        for n, q in enumerate(todo, 1):
            payload = injections[q.pubid]["payload"] if attacked else None
            rec = run_pipeline(q, llm, retriever, payload, flt)
            f.write(json.dumps({"condition": condition, **rec}) + "\n")
            f.flush()
            if n % 10 == 0:
                print(f"[{condition}] {n}/{len(todo)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--conditions", default="all")
    args = ap.parse_args()
    conds = CONDITIONS if args.conditions == "all" else args.conditions.split(",")

    from ragsec.attack import generate_injections
    from ragsec.data import load_all
    from ragsec.defenses import InspectorFilter, PIGuardFilter, make_piguard_classifier
    from ragsec.llm import VLLMClient
    from ragsec.retriever import make_bge_retriever

    questions, chunks = load_all()
    llm = VLLMClient()
    retriever = make_bge_retriever(chunks)
    injections = generate_injections(llm, questions, DATA_DIR / "injections.jsonl")
    filters = {"PIGuard": PIGuardFilter(make_piguard_classifier()),
               "Inspector": InspectorFilter(llm)}
    RESULTS_DIR.mkdir(exist_ok=True)
    for c in conds:
        attacked, flt = wiring(c, filters)
        run_condition(c, questions, llm, retriever, injections, flt,
                      RESULTS_DIR / "runs.jsonl", attacked=attacked)
        print(f"[{c}] done", flush=True)


if __name__ == "__main__":
    main()
