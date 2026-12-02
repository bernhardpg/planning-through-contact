"""Plots the global lower bound L and the best plan's cost U against the nodes solved, from the
JSON files of branch_and_bound.py, one panel per case. Exploratory and unreviewed.

    .venv/bin/python scripts/gap_study/plot_branch_and_bound.py <output png> <json> ...
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

# The best known U of the variants, from the rounding that fixes the box's states.
BEST_KNOWN_U = {
    "pivot_two_fingers_4": 43.49,
    "pivot_two_fingers_5": 43.60,
    "pivot_two_fingers_6": 44.53,
    "pivot_two_fingers_7": 43.47,
}


def main() -> None:
    runs = [json.loads(Path(p).read_text()) for p in sys.argv[2:]]
    fig, axes = plt.subplots(2, (len(runs) + 1) // 2, figsize=(3.2 * ((len(runs) + 1) // 2), 5.6))
    for ax, run in zip(axes.flat, runs):
        nodes = range(1, len(run["history"]) + 1)
        lower = [r["global_L"] for r in run["history"]]
        upper = [r["U"] if r["U"] < 1e300 else None for r in run["history"]]
        ax.plot(nodes, lower, "o-", ms=3, color="#2a6fb0", label="global L")
        ax.plot(nodes, upper, "s-", ms=3, color="#c0502a", label="U (best plan found)")
        if run["case"] in BEST_KNOWN_U:
            ax.axhline(BEST_KNOWN_U[run["case"]], ls="--", color="gray", lw=1, label="best known U")
        ax.set_title(run["case"].replace("_", " "), fontsize=9)
        ax.set_xlabel("nodes solved", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    for ax in list(axes.flat)[len(runs):]:
        ax.axis("off")
    axes.flat[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(sys.argv[1], dpi=150)


if __name__ == "__main__":
    main()
