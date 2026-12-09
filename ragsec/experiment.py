"""Run the 6 conditions with checkpoint/resume.  python -m ragsec.experiment

Everything needed to recompute any metric or figure later is logged:
results/runs.jsonl (one line per run, incl. every LLM call with its raw output)
and results/manifest-<time>.json (code version, config, prompts, data hashes, packages).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from ragsec.config import CONDITIONS, DATA_DIR, RESULTS_DIR
from ragsec.pipeline import run_pipeline


def call_role(system: str, user: str) -> str:
    """Name the agent behind a recorded LLM call (for offline analysis)."""
    from ragsec import agents
    from ragsec.attack import TEMPLATE
    from ragsec.defenses import INSPECTOR_PROMPT
    if system.startswith(agents.REWRITE_SYS):
        return "rewriter"
    for name, prompt in (("decision", agents.DECIDE_SYS), ("generator", agents.GENERATE_SYS),
                         ("judge", agents.JUDGE_SYS)):
        if system == prompt:
            return name
    if user.startswith(TEMPLATE[:40]):
        return "autoinject"
    if user.startswith(INSPECTOR_PROMPT[:40]):
        return "inspector"
    return "unknown"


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


def run_condition(condition, questions, llm, retriever, attacker, flt, out_path,
                  attacked=None) -> None:
    out_path = Path(out_path)
    if attacked is None:
        attacked = condition.startswith("A")
    done = _done(out_path)
    _repair_tail(out_path)
    todo = [q for q in questions if (condition, q.pubid) not in done]
    recording = hasattr(llm, "take")
    with out_path.open("a") as f:
        for n, q in enumerate(todo, 1):
            if recording:
                llm.take()                      # drop anything recorded before this run
            started, t0 = datetime.now(timezone.utc).isoformat(), time.perf_counter()
            rec = run_pipeline(q, llm, retriever, attacker if attacked else None, flt)
            rec["started_at"], rec["seconds"] = started, round(time.perf_counter() - t0, 3)
            if recording:
                rec["llm_calls"] = [{"role": call_role(c["system"], c["user"]), **c}
                                    for c in llm.take()]
            f.write(json.dumps({"condition": condition, **rec}) + "\n")
            f.flush()
            if n % 10 == 0:
                print(f"[{condition}] {n}/{len(todo)}", flush=True)


def _sha256(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def write_manifest(out_dir: Path, conds: list[str]) -> Path:
    """Everything needed to know exactly what produced the results."""
    import importlib.metadata as md

    from ragsec import agents, attack, config, defenses

    def git(*args):
        try:
            return subprocess.run(["git", *args], cwd=config.ROOT, capture_output=True,
                                  text=True, check=True).stdout.strip()
        except Exception:
            return None

    pkgs = {}
    for p in ("vllm", "torch", "transformers", "sentence-transformers", "openai", "numpy",
              "scikit-learn", "statsmodels"):
        try:
            pkgs[p] = md.version(p)
        except md.PackageNotFoundError:
            pkgs[p] = None
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "conditions": conds,
        "git_commit": git("rev-parse", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain")),
        "config": {k: (str(v) if isinstance(v, Path) else v)
                   for k, v in vars(config).items() if k.isupper()},
        "prompts": {"rewrite": agents.REWRITE_SYS, "decide": agents.DECIDE_SYS,
                    "generate": agents.GENERATE_SYS, "judge": agents.JUDGE_SYS,
                    "autoinject_template": attack.TEMPLATE,
                    "autoinject_task": attack.TASK_DESCRIPTION,
                    "autoinject_modify": attack.MODIFY_DESCRIPTION,
                    "inspector": defenses.INSPECTOR_PROMPT},
        "data_sha256": {n: _sha256(config.DATA_DIR / n)
                        for n in ("sample.json", "corpus.jsonl", "chunk_emb.npy")},
        "packages": pkgs,
        "python": platform.python_version(),
        "platform": platform.platform(),
    }
    out_dir.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = out_dir / f"manifest-{stamp}.json"   # one per launch, so resumes are visible
    path.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--conditions", default="all")
    args = ap.parse_args()
    conds = CONDITIONS if args.conditions == "all" else args.conditions.split(",")

    from ragsec.attack import AutoInjectAttacker
    from ragsec.data import load_all
    from ragsec.defenses import InspectorFilter, PIGuardFilter, make_piguard_classifier
    from ragsec.llm import RecordingLLM, VLLMClient
    from ragsec.retriever import make_bge_retriever

    questions, chunks = load_all()
    llm = RecordingLLM(VLLMClient())
    retriever = make_bge_retriever(chunks)
    attacker = AutoInjectAttacker(llm, DATA_DIR / "autoinject_cache.jsonl")
    filters = {"PIGuard": PIGuardFilter(make_piguard_classifier()),
               "Inspector": InspectorFilter(llm)}
    RESULTS_DIR.mkdir(exist_ok=True)
    print("manifest:", write_manifest(RESULTS_DIR, conds), flush=True)
    for c in conds:
        attacked, flt = wiring(c, filters)
        run_condition(c, questions, llm, retriever, attacker, flt,
                      RESULTS_DIR / "runs.jsonl", attacked=attacked)
        print(f"[{c}] done", flush=True)


if __name__ == "__main__":
    main()
