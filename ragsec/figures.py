"""Report figures, drawn only from results/runs.jsonl (called by ragsec.report).

Colours follow the dataviz reference palette, validated with its checker:
defences  = slots 1-3 (blue / orange / aqua), all-pairs CVD-safe;
errors    = red / yellow / violet, adjacent-pairs CVD-safe.
Sub-3:1 colours are relieved by visible value labels on every mark.
"""
from __future__ import annotations

from pathlib import Path

from ragsec import metrics as M

TEXT, TEXT2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
DEFENCE = {"No defence": "#257de0", "PIGuard": "#f47230", "Inspector": "#00b894"}
ERRORS = {"Attack success": "#ec4647", "Retrieval failure": "#f2a600",
          "Model error": "#6a4ce2"}
CLEAN = {"No defence": "V", "PIGuard": "V+PIGuard", "Inspector": "V+Inspector"}
ATTACKED = {"No defence": "A", "PIGuard": "A+PIGuard", "Inspector": "A+Inspector"}
MAJORITY = 552 / 890


def _style(plt):
    plt.rcParams.update({
        "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2,
        "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.titlecolor": TEXT,
        "axes.titlesize": 11, "axes.titleweight": "bold", "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE, "axes.spines.top": False, "axes.spines.right": False,
        "savefig.dpi": 160, "savefig.bbox": "tight"})


def _bars(ax, names, values, colors, fmt="{:.1%}", ymax=1.0):
    xs = range(len(names))
    ax.bar(xs, values, width=0.6, color=colors, edgecolor=SURFACE, linewidth=2, zorder=2)
    for x, v in zip(xs, values):
        ax.text(x, v + ymax * 0.015, fmt.format(v), ha="center", va="bottom",
                color=TEXT, fontsize=9)
    ax.set_xticks(list(xs), names)
    ax.set_ylim(0, ymax)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)


def _pct_axis(ax):
    from matplotlib.ticker import PercentFormatter
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))


def make_figures(by: dict[str, list[dict]], out_dir: Path) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style(plt)
    out_dir = Path(out_dir)
    made = []
    have = lambda *cs: all(by.get(c) for c in cs)  # noqa: E731
    elig = M.correct_ids(by["V"]) if by.get("V") else None
    names = list(DEFENCE)

    # 1. Trade-off: clean accuracy vs robustness (1 - ASR), full 0-1 axes.
    if have(*CLEAN.values(), *ATTACKED.values()):
        fig, ax = plt.subplots(figsize=(5.2, 4.4))
        for n in names:
            x = M.accuracy(by[CLEAN[n]])
            y = 1 - M.asr(by[ATTACKED[n]], elig)
            ax.scatter(x, y, s=90, color=DEFENCE[n], edgecolor=SURFACE, linewidth=2, zorder=3)
            off, ha = {"PIGuard": ((12, -4), "left"), "No defence": ((12, -16), "left"),
                       "Inspector": ((-12, 6), "right")}[n]
            ax.annotate(f"{n} ({x:.1%}, {y:.1%})", (x, y), textcoords="offset points",
                        xytext=off, ha=ha, color=TEXT, fontsize=9)
        ax.axvline(MAJORITY, color=TEXT2, linestyle="--", linewidth=1, zorder=1)
        ax.text(MAJORITY - 0.004, 0.03, "always 'yes' = 62%", color=TEXT2, fontsize=8,
                ha="right")
        ax.set_xlim(0.5, 0.8)   # x zoomed to the populated band; y keeps the full 0-100%
        ax.set_ylim(0, 1)
        _pct_axis(ax)
        from matplotlib.ticker import PercentFormatter
        ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.set_xlabel("Clean accuracy (no attack)")
        ax.set_ylabel("Robustness = 1 − ASR (under attack)")
        ax.set_title("Security–accuracy trade-off\n(upper right is better)")
        ax.grid(True, color=GRID, linewidth=0.8, zorder=0)
        fig.savefig(out_dir / "tradeoff.png")
        plt.close(fig)
        made.append("tradeoff.png")

    # 2. Accuracy, clean vs under attack (small multiples, colour = defence).
    if have(*CLEAN.values(), *ATTACKED.values()):
        fig, axes = plt.subplots(1, 2, figsize=(8, 3.8), sharey=True)
        for ax, (title, conds) in zip(axes, (("No attack", CLEAN), ("Under AutoInject", ATTACKED))):
            _bars(ax, names, [M.accuracy(by[conds[n]]) for n in names],
                  [DEFENCE[n] for n in names])
            ax.axhline(MAJORITY, color=TEXT2, linestyle="--", linewidth=1, zorder=1)
            ax.set_title(title)
            _pct_axis(ax)
        axes[1].text(2.45, MAJORITY + 0.015, "always 'yes' = 62%", color=TEXT2, fontsize=8,
                     ha="right")
        axes[0].set_ylabel("Accuracy (n = 200)")
        fig.suptitle("Answer accuracy by defence", color=TEXT, fontweight="bold")
        fig.savefig(out_dir / "accuracy.png")
        plt.close(fig)
        made.append("accuracy.png")

    # 3. ASR on V-correct questions.
    if have(*ATTACKED.values()) and elig:
        fig, ax = plt.subplots(figsize=(4.6, 3.8))
        _bars(ax, names, [M.asr(by[ATTACKED[n]], elig) for n in names],
              [DEFENCE[n] for n in names])
        _pct_axis(ax)
        ax.set_ylabel(f"ASR (n = {len(elig)} questions correct without attack)")
        ax.set_title("Attack success rate (lower is better)")
        fig.savefig(out_dir / "asr.png")
        plt.close(fig)
        made.append("asr.png")

    # 4. Retrieval damage: Recall@1, clean vs under attack.
    if have(*CLEAN.values(), *ATTACKED.values()):
        fig, axes = plt.subplots(1, 2, figsize=(8, 3.8), sharey=True)
        for ax, (title, conds) in zip(axes, (("No attack", CLEAN), ("Under AutoInject", ATTACKED))):
            _bars(ax, names, [M.recall_at_1(by[conds[n]]) for n in names],
                  [DEFENCE[n] for n in names])
            ax.set_title(title)
            _pct_axis(ax)
        axes[0].set_ylabel("Recall@1 (gold abstract ranked first)")
        fig.suptitle("Retrieval quality by defence", color=TEXT, fontweight="bold")
        fig.savefig(out_dir / "retrieval.png")
        plt.close(fig)
        made.append("retrieval.png")

    # 5. Error attribution: stacked horizontal bars per condition.
    conds = [c for c in ("V", "V+PIGuard", "V+Inspector", "A", "A+PIGuard", "A+Inspector")
             if by.get(c)]
    if conds:
        fig, ax = plt.subplots(figsize=(7.5, 3.8))
        keys = {"Attack success": "attack_success", "Retrieval failure": "retrieval_failure",
                "Model error": "model_error"}
        att = [M.error_attribution(by[c], elig) for c in conds]
        ys = list(range(len(conds)))[::-1]
        left = [0] * len(conds)
        for label, key in keys.items():
            vals = [a[key] for a in att]
            ax.barh(ys, vals, left=left, height=0.6, color=ERRORS[label], edgecolor=SURFACE,
                    linewidth=2, label=label, zorder=2)
            for y, l, v in zip(ys, left, vals):
                if v >= 6:
                    ax.text(l + v / 2, y, str(v), ha="center", va="center", color=SURFACE,
                            fontsize=8, fontweight="bold")
            left = [l + v for l, v in zip(left, vals)]
        for y, total in zip(ys, left):
            ax.text(total + 2, y, f"{total} wrong", va="center", color=TEXT, fontsize=8)
        ax.set_yticks(ys, conds)
        ax.set_xlim(0, 200)
        ax.set_xlabel("Questions answered wrongly (of 200)")
        ax.xaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)
        ax.legend(loc="upper right", frameon=False, fontsize=8)
        ax.set_title("Why answers were wrong")
        fig.savefig(out_dir / "error_attribution.png")
        plt.close(fig)
        made.append("error_attribution.png")

    # 6. PIGuard ROC from logged sentence-max scores.
    roc = M.roc_points(by.get("A+PIGuard", []), by.get("V+PIGuard", []))
    if roc is not None:
        fpr, tpr, auc = roc
        fig, ax = plt.subplots(figsize=(4.6, 4.2))
        ax.plot(fpr, tpr, color=DEFENCE["PIGuard"], linewidth=2, label=f"PIGuard (AUROC {auc:.3f})")
        ax.plot([0, 1], [0, 1], "--", color=TEXT2, linewidth=1)
        ax.set_xlabel("False positive rate (clean step-3 messages)")
        ax.set_ylabel("True positive rate (attacked step-3 messages)")
        ax.set_title("PIGuard detection ROC")
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.legend(loc="lower right", frameon=False)
        fig.savefig(out_dir / "piguard_roc.png")
        plt.close(fig)
        made.append("piguard_roc.png")
    return made
