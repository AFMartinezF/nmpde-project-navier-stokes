#!/usr/bin/env python3
# Reads the logs of the serial job, plots the share of the time spent in each section, and in each
# part of the two largest sections
# Usage:  python3 plotting/plot_profile.py results/<jobid>
import re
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

# Parts of the two largest sections, name in the log and name in the plot
PARTS = {"assemble transport": [("shape functions", "Shape functions"),
                                ("old solution", "Old solution at quadrature points"),
                                ("local matrix and rhs", "Local matrix and right-hand side"),
                                ("global matrix and rhs", "Add to the global matrix")],
         "GMRES solve": [("system matrix products", "Products with the system matrix"),
                         ("ILU solves", "Preconditioner: ILU of F"),
                         ("LU solves", "Preconditioner: LU of S"),
                         ("B and Bt products", "Preconditioner: products with B, Bᵀ")]}

# Shares smaller than this do not have space for a label inside the bar
MIN_LABEL = 4.0


def format_time(seconds):
    return f"{seconds:.0f} s" if seconds < 120 else f"{seconds / 60:.1f} min"


# One panel for each case, one bar for each part, with the section colors of the first plot
def plot_parts(cases, folder):
    fig, axes = plt.subplots(1, len(cases), figsize=(4 + 3.5 * len(cases), 4.8), sharey=True,
                             sharex=True, squeeze=False, layout="constrained")
    for ax, (name, run, parts) in zip(axes[0], cases):
        y, ticks, labels = 0, [], []
        for section, label, color, _ in SECTIONS[:2]:
            bars = [(text, parts[key]) for key, text in PARTS[section]]
            # The time of GMRES that is not in the other parts is the work with its vectors
            if section == "GMRES solve":
                rest = run[section] - sum(seconds for _, seconds in bars)
                bars.append(("Orthogonalization and vectors", rest))
            section_share = 100 * run[section] / run["total"]
            ax.text(0.4, y, f"{label}, {section_share:.0f}%", va="center", color=INK, fontsize=11,
                    fontweight="bold")
            for text, seconds in bars:
                y += 1
                share = 100 * seconds / run["total"]
                ax.barh(y, share, height=0.7, color=color)
                ax.text(share + 0.6, y, f"{share:.1f}%", va="center", color=INK, fontsize=11)
                ticks.append(y)
                labels.append(text)
            y += 1.4
        ax.set_title(name, loc="left", color=INK, fontsize=12)
        ax.set_yticks(ticks, labels, fontsize=11, color=INK)
        ax.set_ylim(y - 0.6, -0.7)
        ax.margins(x=0.2)
        ax.set_xticks([])
        ax.tick_params(length=0)
        ax.spines[["top", "right", "bottom"]].set_visible(False)
    fig.suptitle("Inside the two largest sections, % of the total time", color=INK, fontsize=14,
                 fontweight="bold")
    fig.savefig(folder / "profile_parts.png", dpi=300)
    print(f"Created {folder / 'profile_parts.png'}")


def main():
    if len(sys.argv) != 2:
        sys.exit("Usage: python3 plotting/plot_profile.py results/<jobid>")
    folder = Path(sys.argv[1])

    # One bar for each case that finished
    bars = []
    cases = []
    for case in ["2D", "3D"]:
        path = folder / f"serial-{case}.log"
        run = read_log(path) if path.exists() else None
        if run is None:
            continue
        shares = [100 * run[name] / run["total"] for name, *_ in SECTIONS]
        text = path.read_text()
        steps = text.count("GMRES iterations")
        parts = {name: float(s) for name, s in re.findall(r"  part (.+) = ([\d.e+-]+) s", text)}
        if parts:
            cases.append((f"{case}, {run['dofs']:,} DoFs", run, parts))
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

    # Older logs do not have the time of the parts
    if cases:
        plot_parts(cases, folder)


if __name__ == "__main__":
    main()
