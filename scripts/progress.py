"""Progress bar for the running experiment (reads results/runs.jsonl; stdlib only).

    python scripts/progress.py           # one snapshot
    python scripts/progress.py --watch   # refresh every 5 s until done (Ctrl+C to quit)
"""
import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "results" / "runs.jsonl"
CONDITIONS = ["V", "A", "A+PIGuard", "A+Inspector", "V+PIGuard", "V+Inspector"]
PER_COND, WIDTH = 200, 30


def bar(done: int, total: int, width: int = WIDTH) -> str:
    fill = int(width * done / total) if total else 0
    return "█" * fill + "░" * (width - fill)


def snapshot() -> tuple[str, int]:
    counts = {c: 0 for c in CONDITIONS}
    correct = {c: 0 for c in CONDITIONS}
    first = last = None
    if RUNS.exists():
        with RUNS.open(encoding="utf-8") as f:
            for line in f:
                try:
                    d = json.loads(line)
                except json.JSONDecodeError:
                    continue
                c = d.get("condition")
                if c in counts:
                    counts[c] += 1
                    correct[c] += d.get("final_answer") == d.get("gold")
                t = d.get("started_at")
                if t:
                    first = first or t
                    last = t
    total, done = PER_COND * len(CONDITIONS), sum(counts.values())
    lines = [f"Experiment  {bar(done, total)}  {done}/{total}  ({100 * done / total:.1f}%)"]
    if first and last and done > 1:
        t0, t1 = datetime.fromisoformat(first), datetime.fromisoformat(last)
        rate = (t1 - t0).total_seconds() / (done - 1)
        eta = rate * (total - done) / 60
        lines[0] += f"  ~{rate:.1f} s/run, ~{eta:.0f} min left"
    for c in CONDITIONS:
        n = counts[c]
        acc = f"acc {100 * correct[c] / n:5.1f}%" if n else ""
        mark = "✓" if n >= PER_COND else ("…" if n else " ")
        lines.append(f"  {mark} {c:12s} {bar(n, PER_COND, 20)} {n:3d}/{PER_COND}  {acc}")
    return "\n".join(lines), done


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--watch", action="store_true")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    while True:
        text, done = snapshot()
        if args.watch:
            print("\033[2J\033[H" + text, flush=True)
        else:
            print(text)
        if not args.watch or done >= PER_COND * len(CONDITIONS):
            break
        time.sleep(5)


if __name__ == "__main__":
    main()
