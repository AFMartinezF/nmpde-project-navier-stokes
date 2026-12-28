#!/usr/bin/env python3
# Reads the logs of a scaling job, writes scaling.csv and the plots in the same folder
# Usage:  python3 plotting/plot_scaling.py results/<jobid>/2D
import csv
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator

INK, GRAY = "#222222", "#8a8a8a"
MAIN = "#257de0"
# The sections of the logs are joined in three groups, with the same colors in all the plots
GROUPS = {"GMRES solve": "#257de0", "assemble": "#f47230", "other": "#8a8a8a"}

# Style similar to theme_bw of ggplot2, with a serif font
plt.rcParams.update({
    "font.family": "DejaVu Serif", "mathtext.fontset": "cm", "font.size": 11, "text.color": INK,
    "axes.edgecolor": "#555555", "axes.linewidth": 0.7, "axes.labelcolor": INK,
    "axes.labelsize": 12, "axes.labelweight": "bold", "axes.titlesize": 12, "axes.titlepad": 10,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": "#ebebeb", "grid.linewidth": 0.8,
    "xtick.color": "#555555", "ytick.color": "#555555", "xtick.labelcolor": INK,
    "ytick.labelcolor": INK, "legend.frameon": False, "legend.fontsize": 9.5,
    "lines.linewidth": 1.8, "lines.markersize": 7, "lines.markeredgecolor": "white"})


def read_log(path):
    text = path.read_text()
    total = re.search(r"Total wallclock time elapsed since start\s*\|\s*([\d.e+-]+)s", text)
    if total is None:
        print(f"Skipping {path.name}, the run did not finish")
        return None
    rows = re.findall(r"^\| (.+?)\s*\|\s*\d+ \|\s*([\d.e+-]+)s \|", text, re.M)
    sections = {name: float(seconds) for name, seconds in rows}
    test, _, processes = path.stem.partition("-n")
    run = {"test": test, "processes": int(processes or 1)}
    run["dofs"] = int(re.search(r"Number of DoFs = (\d+)", text).group(1))
    run["gmres_iterations"] = sum(int(n) for n in re.findall(r"(\d+) GMRES iterations", text))
    run["total"] = float(total.group(1))
    return {**run, **sections}


# Time of each group, "assemble" has the transport term and the constant matrices
def group_times(run):
    solve = run["GMRES solve"]
    assemble = run["assemble transport"] + run["assemble constant matrices"]
    return {"GMRES solve": solve, "assemble": assemble, "other": run["total"] - solve - assemble}


def make_axes(title, ylabels):
    fig, axes = plt.subplots(1, len(ylabels), figsize=(4.7 * len(ylabels), 4.2),
                             layout="constrained")
    fig.get_layout_engine().set(wspace=0.05)
    fig.suptitle(title, fontsize=15)
    for ax, ylabel in zip(axes, ylabels):
        ax.set_xscale("log", base=2)
        ax.set_xlabel("MPI processes")
        ax.set_ylabel(ylabel)
    return fig, axes


def finish(fig, axes, runs, path, show_dofs=False):
    labels = [str(run["processes"]) for run in runs]
    if show_dofs:
        labels = [f"{run['processes']}\n{run['dofs'] / 1000:.0f}k DoFs" for run in runs]
    for ax in axes:
        ax.set_xticks([run["processes"] for run in runs], labels)
        ax.minorticks_off()
        ax.margins(x=0.1)
    fig.savefig(path, dpi=200)
    print(f"Created {path}")


def plot_efficiency(ax, processes, efficiency, formula):
    ax.axhline(1.0, linestyle="--", color=GRAY, linewidth=1.2, label="Ideal")
    ax.plot(processes, efficiency, "o-", color=MAIN, label=f"Measured, ${formula}$")
    ax.set_ylim(0, 1.08)
    ax.legend(loc="lower left")


def plot_times(ax, processes, runs):
    for name, color in GROUPS.items():
        ax.plot(processes, [group_times(run)[name] for run in runs], "o-", color=color, label=name)
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5))


# The speedup uses T*, the time of the serial code, and the efficiency uses T1, the time of the
# MPI code with 1 process
def plot_strong(runs, serial, folder):
    processes = [run["processes"] for run in runs]
    times = [run["total"] for run in runs]
    title = f"Strong scaling, {runs[0]['dofs']:,} DoFs"
    fig, axes = make_axes(title, ["Speedup", "Efficiency", "Time (s)"])

    # Without the serial code the speedup also uses T1
    reference, symbol = (serial["total"], "T^*") if serial else (times[0], "T_1")
    axes[0].plot(processes, processes, "--", color=GRAY, linewidth=1.2, label="Ideal")
    axes[0].plot(processes, [reference / time for time in times], "o-", color=MAIN,
                 label=f"Measured, ${symbol} / T_p$")
    axes[0].set_yscale("log", base=2)
    axes[0].yaxis.set_major_formatter("{x:g}")
    axes[0].legend(loc="upper left")

    efficiency = [times[0] / (p * time) for p, time in zip(processes, times)]
    plot_efficiency(axes[1], processes, efficiency, "T_1 / (p\\,T_p)")

    axes[2].set_yscale("log")
    axes[2].yaxis.set_major_locator(LogLocator(subs=(1, 3)))
    axes[2].yaxis.set_major_formatter("{x:g}")
    plot_times(axes[2], processes, runs)
    finish(fig, axes, runs, folder / "strong.png")


def plot_weak(runs, folder):
    processes = [run["processes"] for run in runs]
    times = [run["total"] for run in runs]
    title = f"Weak scaling, about {runs[0]['dofs'] / 1000:.0f}k DoFs per process"
    fig, axes = make_axes(title, ["GMRES iterations", "Efficiency", "Time (s)"])

    axes[0].plot(processes, [run["gmres_iterations"] for run in runs], "o-", color=MAIN)
    axes[0].set_ylim(bottom=0)

    plot_efficiency(axes[1], processes, [times[0] / time for time in times], "T_1 / T_p")

    axes[2].axhline(times[0], linestyle="--", color=GRAY, linewidth=1.2, label="ideal total")
    axes[2].plot(processes, times, "o-", color=INK, label="total")
    plot_times(axes[2], processes, runs)
    axes[2].set_ylim(bottom=0)
    finish(fig, axes, runs, folder / "weak.png", show_dofs=True)


def main():
    if len(sys.argv) != 2:
        sys.exit("Usage: python3 plotting/plot_scaling.py results/<jobid>/2D")
    folder = Path(sys.argv[1])
    logs = [path for path in folder.glob("*.log") if path.name != "run.log"]
    runs = [run for run in map(read_log, logs) if run]
    if not runs:
        sys.exit(f"No finished runs in {folder}")
    runs.sort(key=lambda run: (run["test"], run["processes"]))

    columns = list(dict.fromkeys(key for run in runs for key in run))
    with open(folder / "scaling.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, columns)
        writer.writeheader()
        writer.writerows(runs)
    print(f"Created {folder / 'scaling.csv'}")

    strong = [run for run in runs if run["test"] == "strong"]
    weak = [run for run in runs if run["test"] == "weak"]
    serial = next((run for run in runs if run["test"] == "strong-serial"), None)
    if strong and strong[0]["processes"] == 1:
        plot_strong(strong, serial, folder)
    if weak and weak[0]["processes"] == 1:
        plot_weak(weak, folder)


if __name__ == "__main__":
    main()
