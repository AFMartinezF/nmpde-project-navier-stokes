#!/usr/bin/env python3
# Reads the logs of the serial job, plots the share of the time spent in each section
# Usage:  python3 plotting/plot_profile.py results/<jobid>
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from plot_scaling import read_log

# Larger sections, name in the log, name in the plot, bar color and text color
SECTIONS = [("assemble transport", "Transport assembly", "#257de0", "white"),
            ("GMRES solve", "GMRES", "#f47230", "#191919"),
            ("preconditioner setup", "Preconditioner setup", "#00b894", "#191919")]
OTHER = ("Other (setup, output...)", "#b8b8b8", "#191919")
INK = "#191919"

# Shares smaller than this do not have space for a label inside the bar
MIN_LABEL = 4.0


def format_time(seconds):
    return f"{seconds:.0f} s" if seconds < 120 else f"{seconds / 60:.1f} min"


def main():
    if len(sys.argv) != 2:
        sys.exit("Usage: python3 plotting/plot_profile.py results/<jobid>")
    folder = Path(sys.argv[1])

    # One bar for each case that finished
    bars = []
    for case in ["2D", "3D"]:
        path = folder / f"serial-{case}.log"
        run = read_log(path) if path.exists() else None
        if run is None:
            continue
        shares = [100 * run[name] / run["total"] for name, *_ in SECTIONS]
        steps = path.read_text().count("GMRES iterations")
        bars.append({"name": f"{case}\n{run['dofs']:,} DoFs\n{steps} time steps",
                     "total": run["total"], "shares": shares + [100 - sum(shares)]})
    if not bars:
        sys.exit(f"No finished runs in {folder}")

    fig, ax = plt.subplots(figsize=(9, 1.5 + 1.05 * len(bars)), layout="constrained")
    left = [0.0] * len(bars)
    for i, (label, color, text_color) in enumerate([s[1:] for s in SECTIONS] + [OTHER]):
        shares = [bar["shares"][i] for bar in bars]
        ax.barh(range(len(bars)), shares, left=left, height=0.5, color=color, label=label,
                edgecolor="white", linewidth=1.5)
        for y, share in enumerate(shares):
            if share >= MIN_LABEL:
                ax.text(left[y] + share / 2, y, f"{share:.0f}%", ha="center", va="center",
                        color=text_color, fontsize=12, fontweight="bold")
        left = [start + share for start, share in zip(left, shares)]

    # Total time at the end of each bar
    for y, bar in enumerate(bars):
        ax.text(101, y, format_time(bar["total"]), va="center", color=INK, fontsize=12)

    ax.set_title("Where the serial solver spends its time", loc="left", color=INK, fontsize=14,
                 fontweight="bold")
    ax.set_yticks(range(len(bars)), [bar["name"] for bar in bars], fontsize=11, color=INK)
    ax.set_xlim(0, 112)
    ax.set_ylim(len(bars) - 0.6, -0.4)
    ax.set_xticks([])
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, 0.02), ncols=len(SECTIONS) + 1,
              frameon=False, fontsize=11, handlelength=1, handleheight=1, columnspacing=1.5)

    fig.savefig(folder / "profile.png", dpi=300)
    print(f"Created {folder / 'profile.png'}")


if __name__ == "__main__":
    main()
