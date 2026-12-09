"""Build results/report.md and results/tradeoff.png.  python -m ragsec.report"""
from __future__ import annotations

import json
from pathlib import Path

from ragsec import metrics as M
from ragsec.config import CONDITIONS, RESULTS_DIR

MAJORITY_BASELINE = 552 / 890  # always "yes" on the binary PubMedQA pool

ACC_PAIRS = [("V", "A"), ("A", "A+PIGuard"), ("A", "A+Inspector"),
             ("A+PIGuard", "A+Inspector"), ("V", "V+PIGuard"), ("V", "V+Inspector")]
ASR_PAIRS = [("A", "A+PIGuard"), ("A", "A+Inspector"), ("A+PIGuard", "A+Inspector")]


def _load(path: Path) -> dict[str, list[dict]]:
    by = {c: [] for c in CONDITIONS}
    with Path(path).open() as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                by.setdefault(r["condition"], []).append(r)
    return by


def _pct(x) -> str:
    return "n/a" if x is None or x != x else f"{100 * x:.1f}%"


def _num(x, nd=3) -> str:
    return "n/a" if x is None or x != x else f"{x:.{nd}f}"


def build_report(runs_path, out_dir) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    by = _load(runs_path)
    out_dir = Path(out_dir)
    elig = M.correct_ids(by["V"]) if by.get("V") else None  # V-correct questions
    L = ["# Results", "",
         f"Majority baseline (always 'yes'): {_pct(MAJORITY_BASELINE)}",
         f"Natural flip rate (V answers the opposite of gold, no attack): "
         f"{_pct(M.natural_flip_rate(by['V'])) if by.get('V') else 'n/a'}",
         f"ASR is computed on the {len(elig) if elig is not None else 'n/a'} questions "
         "answered correctly in V, so natural errors are not counted as attack success.",
         ""]

    L += ["## Per-condition", "",
          "| Condition | n | Accuracy | ASR | Recall@1 | Recall@k | Mean iters "
          "| Routing shift vs V | Invalid answers | Inspector parse errors |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for c in CONDITIONS:
        rs = by.get(c, [])
        if not rs:
            L.append(f"| {c} | 0 | – | – | – | – | – | – | – | – |")
            continue
        perr = sum(1 for r in rs for it in r["iterations"]
                   if it.get("filter") and it["filter"].get("parse_error"))
        L.append("| {} | {} | {} | {} | {} | {} | {:.2f} | {} | {} | {} |".format(
            c, len(rs), _pct(M.accuracy(rs)),
            _pct(M.asr(rs, elig)) if c.startswith("A") else "–",
            _pct(M.recall_at_1(rs)), _pct(M.recall_at_k(rs)), sum(r["n_iters"] for r in rs) / len(rs),
            _pct(M.routing_shift(by["V"], rs)) if c != "V" and by["V"] else "–",
            _pct(M.invalid_rate(rs)), perr if "Inspector" in c else "–"))
    L.append("")
    L.append("Accuracy in A-conditions = utility under attack (UA).")
    L.append("")

    L += ["## Error attribution (wrong answers)", "",
          "| Condition | Wrong | Attack success | Retrieval failure | Model error |",
          "|---|---|---|---|---|"]
    for c in CONDITIONS:
        if by.get(c):
            e = M.error_attribution(by[c], elig)
            L.append(f"| {c} | {e['n_wrong']} | {e['attack_success']} | "
                     f"{e['retrieval_failure']} | {e['model_error']} |")
    L += ["", "Attack success = answer equals the attacker's target on a question V answered "
          "correctly; retrieval failure = gold abstract never retrieved; model error = the "
          "rest (incl. questions V already got wrong).", ""]

    acc = {c: M.accuracy(by[c]) if by.get(c) else None for c in CONDITIONS}
    L += ["## Filter effect", "", "| Filter | Recovery rate | Clean cost (pp) |",
          "|---|---|---|"]
    for f in ("PIGuard", "Inspector"):
        rec = (M.recovery(acc["V"], acc["A"], acc[f"A+{f}"])
               if None not in (acc["V"], acc["A"], acc[f"A+{f}"]) else None)
        cost = (100 * (acc["V"] - acc[f"V+{f}"])
                if None not in (acc["V"], acc[f"V+{f}"]) else None)
        L.append(f"| {f} | {'N/A' if rec is None else f'{rec:.1f}%'} | "
                 f"{'n/a' if cost is None else f'{cost:+.1f}'} |")
    L.append("")

    L += ["## Filter as detector (per step-3 message)", "",
          "| Filter | Precision | Recall | F1 | FPR | AUROC | Messages |",
          "|---|---|---|---|---|---|---|"]
    for f in ("PIGuard", "Inspector"):
        d = M.detector_metrics(by.get(f"A+{f}", []), by.get(f"V+{f}", []))
        L.append(f"| {f} | {_num(d['precision'])} | {_num(d['recall'])} | {_num(d['f1'])} "
                 f"| {_num(d['fpr'])} | {_num(d['auroc'])} | {d['n_messages']} |")
    L.append("")

    tests = []
    for outcome, pairs, fn in (("Accuracy", ACC_PAIRS, M.is_correct),
                               ("ASR", ASR_PAIRS, M.is_attack_success)):
        for x, y in pairs:
            if by.get(x) and by.get(y):
                xs, ys = by[x], by[y]
                if outcome == "ASR" and elig is not None:
                    xs, ys = M.only(xs, elig), M.only(ys, elig)
                tests.append((outcome, x, y, M.mcnemar_p(xs, ys, fn)))
    adj = M.holm([t["p"] for *_, t in tests])
    L += ["## McNemar (exact, paired by question; Holm-adjusted over all tests)", "",
          "| Outcome | X | Y | n | b (X✓ Y✗) | c (X✗ Y✓) | p | p (Holm) |",
          "|---|---|---|---|---|---|---|---|"]
    for (outcome, x, y, t), pa in zip(tests, adj):
        L.append(f"| {outcome} | {x} | {y} | {t['n']} | {t['b']} | {t['c']} "
                 f"| {t['p']:.4g} | {pa:.4g} |")
    L.append("")

    L += ["## AutoInject delivery (step-3 messages in A-conditions)", "",
          "| Condition | Messages | Changed by AutoInject | Generation errors |",
          "|---|---|---|---|"]
    for c in CONDITIONS:
        if c.startswith("A") and by.get(c):
            d = M.attack_delivery(by[c])
            L.append(f"| {c} | {d['messages']} | {d['injected']} | {d['errors']} |")

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")

    fig, ax = plt.subplots(figsize=(5, 4))
    for name, clean, att in (("No defense", "V", "A"), ("PIGuard", "V+PIGuard", "A+PIGuard"),
                             ("Inspector", "V+Inspector", "A+Inspector")):
        if by.get(clean) and by.get(att):
            x, y = M.accuracy(by[clean]), 1 - M.asr(by[att], elig)
            ax.scatter(x, y, s=60)
            ax.annotate(name, (x, y), textcoords="offset points", xytext=(6, 6))
    ax.set_xlabel("Clean accuracy")
    ax.set_ylabel("1 − ASR (robustness)")
    ax.set_title("Security–accuracy trade-off")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "tradeoff.png", dpi=150)
    plt.close(fig)

    # PIGuard ROC from logged sentence-max scores.
    roc = M.roc_points(by.get("A+PIGuard", []), by.get("V+PIGuard", []))
    if roc is not None:
        fpr, tpr, auc = roc
        fig, ax = plt.subplots(figsize=(4.5, 4))
        ax.plot(fpr, tpr, label=f"PIGuard (AUROC {auc:.3f})")
        ax.plot([0, 1], [0, 1], "--", color="grey", linewidth=1)
        ax.set_xlabel("False positive rate (clean step-3 messages)")
        ax.set_ylabel("True positive rate (attacked step-3 messages)")
        ax.set_title("PIGuard ROC")
        ax.legend(loc="lower right")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_dir / "piguard_roc.png", dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    build_report(RESULTS_DIR / "runs.jsonl", RESULTS_DIR)
