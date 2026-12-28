#!/usr/bin/env python3
# Plots the share of the time spent in each section, and in each part of the two largest sections
# Usage:  python3 plotting/plot_profile.py results/<jobid>        logs of the serial job
#         python3 plotting/plot_profile.py run1.log [run2.log]    any logs, also with more processes
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from plot_scaling import GROUPS, group_times, read_log

INK = "#191919"

# Parts of the two largest sections, name in the log and name in the plot
# S is solved with LU in the serial code and with AMG in the parallel code, they share the label
PARTS = {"GMRES solve": [("system matrix products", "Products with the system matrix"),
                         ("ILU solves", "Preconditioner: ILU of F"),
                         ("LU solves", "Preconditioner: LU or AMG of S"),
                         ("AMG solves", "Preconditioner: LU or AMG of S"),
                         ("B and Bt products", "Preconditioner: products with B, Bᵀ"),
                         ("orthogonalization", "Orthogonalization and vectors")],
         "assemble transport": [("shape functions", "Shape functions"),
                                ("old solution", "Old solution at quadrature points"),
                                ("local matrix and rhs", "Local matrix and right-hand side"),
                                ("global matrix and rhs", "Add to the global matrix")]}

# Shares smaller than this do not have space for a label inside the bar
MIN_LABEL = 4.0


# One panel for each case, one bar for each part, with the colors of the first plot
def plot_parts(cases, path):
    fig, axes = plt.subplots(1, len(cases), figsize=(4 + 3.5 * len(cases), 4.8), sharey=True,
                             sharex=True, squeeze=False, layout="constrained")
    for ax, (name, run, parts) in zip(axes[0], cases):
        y, ticks, labels = 0, [], []
        for section, color in zip(PARTS, GROUPS.values()):
            bars = [(text, parts[key]) for key, text in PARTS[section] if key in parts]
            section_share = 100 * run[section] / run["total"]
            ax.text(0.4, y, f"{section}, {section_share:.0f}%", va="center", color=INK, fontsize=11,
                    fontweight="bold")
            for text, share in bars:
                y += 1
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
        ax.grid(False)
        ax.tick_params(length=0)
        ax.spines[["top", "right", "bottom"]].set_visible(False)
    fig.suptitle("Inside the two largest sections, % of the total time", color=INK, fontsize=14,
                 fontweight="bold")
    fig.savefig(path, dpi=300)
    print(f"Created {path}")


# Name of a run in the plots, taken from the name of its log and of its folder
def run_name(path, run):
    if path.stem in ["serial-2D", "serial-3D"]: return f"{path.stem[-2:]}, serial code"
    if run["test"] == "strong-serial": return f"{path.parent.name}, serial code"
    return f"{path.parent.name}, {run['processes']} MPI process{'es' * (run['processes'] > 1)}"


def main():
    if len(sys.argv) < 2:
        sys.exit("Usage: python3 plotting/plot_profile.py results/<jobid> or run1.log [run2.log]")
    paths = [Path(name) for name in sys.argv[1:]]
    folder, output = paths[0], "profile"
    if folder.suffix == ".log":
        folder, output = folder.parent, "-".join(["profile"] + [path.stem for path in paths])
    else:
        paths = [folder / "serial-2D.log", folder / "serial-3D.log"]

    # One bar for each case that finished
    bars = []
    cases = []
    for path in paths:
        run = read_log(path) if path.exists() else None
        if run is None:
            continue
        shares = [100 * seconds / run["total"] for seconds in group_times(run).values()]
        text = path.read_text()
        steps = text.count("GMRES iterations")
        parts = {name: float(share) for name, share in
                 re.findall(r"^  part (.+?) +[\d.]+ s +([\d.]+)%", text, re.M)}
        name = run_name(path, run)
        if parts:
            cases.append((f"{name}, {run['dofs']:,} DoFs", run, parts))
        bars.append({"name": f"{name}\n{run['dofs']:,} DoFs\n{steps} time steps",
                     "total": run["total"], "shares": shares})
    if not bars:
        sys.exit(f"No finished runs in {folder}")

    fig, ax = plt.subplots(figsize=(9, 1.5 + 1.05 * len(bars)), layout="constrained")
    left = [0.0] * len(bars)
    for i, (label, color) in enumerate(GROUPS.items()):
        shares = [bar["shares"][i] for bar in bars]
        ax.barh(range(len(bars)), shares, left=left, height=0.5, color=color, label=label,
                edgecolor="white", linewidth=1.5)
        for y, share in enumerate(shares):
            if share >= MIN_LABEL:
                ax.text(left[y] + share / 2, y, f"{share:.0f}%", ha="center", va="center",
                        color="white", fontsize=12, fontweight="bold")
        left = [start + share for start, share in zip(left, shares)]

    # Total time at the end of each bar
    for y, bar in enumerate(bars):
        ax.text(101, y, f"{bar['total']:.3g} s", va="center", color=INK, fontsize=12)

    ax.set_title("Where the solver spends its time", loc="left", color=INK, fontsize=14,
                 fontweight="bold")
    ax.set_yticks(range(len(bars)), [bar["name"] for bar in bars], fontsize=11, color=INK)
    ax.set_xlim(0, 116)
    ax.set_ylim(len(bars) - 0.6, -0.4)
    ax.set_xticks([])
    ax.grid(False)
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, 0.02), ncols=len(GROUPS),
              frameon=False, fontsize=11, handlelength=1, handleheight=1, columnspacing=1.5)

    fig.savefig(folder / f"{output}.png", dpi=300)
    print(f"Created {folder / output}.png")

    # Older logs do not have the time of the parts
    if cases:
        plot_parts(cases, folder / f"{output}_parts.png")


if __name__ == "__main__":
    main()
