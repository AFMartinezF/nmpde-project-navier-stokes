#!/usr/bin/env python3
# Reads the logs of a scaling job, writes scaling.csv and the plots in the same folder
# Usage:  python3 plotting/plot_scaling.py results/<jobid>
import csv
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
GRAY = "#666666"

# One-time or file writing sections, not counted in the solver time
EXCLUDED = ["setup", "output"]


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
    excluded_time = sum(sections.get(name, 0.0) for name in EXCLUDED)
    run["solver"] = round(run["total"] - excluded_time, 6)
    return {**run, **sections}


def make_axes(title, panels):
    fig, axes = plt.subplots(1, panels, figsize=(5 * panels, 4.2), layout="constrained")
    fig.suptitle(title)
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_xlabel("MPI processes")
        ax.grid(color="#e5e5e5", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    return fig, axes


def finish(fig, axes, processes, path):
    for ax in axes:
        ax.set_xticks(processes, [str(p) for p in processes])
        ax.minorticks_off()
        ax.legend(frameon=False, fontsize=8)
    fig.savefig(path, dpi=200)
    print(f"Created {path}")


def plot_strong(runs, serial, sections, folder):
    processes = [run["processes"] for run in runs]
    times = [run["solver"] for run in runs]
    fig, axes = make_axes(f"Strong scaling, {runs[0]['dofs']:,} DoFs", 3)

    references = [("T1 / Tp (MPI code on 1 process)", times[0])]
    if serial:
        references.append(("T* / Tp (original serial code)", serial["solver"]))
    for (label, reference), color in zip(references, COLORS):
        speedup = [reference / time for time in times]
        efficiency = [s / p for s, p in zip(speedup, processes)]
        axes[0].plot(processes, speedup, "o-", color=color, linewidth=2, label=label)
        axes[1].plot(processes, efficiency, "o-", color=color, linewidth=2, label=label)
    axes[0].plot(processes, processes, "--", color=GRAY, label="Ideal")
    axes[1].axhline(1.0, linestyle="--", color=GRAY, label="Ideal")
    axes[0].set_yscale("log", base=2)
    axes[0].yaxis.set_major_formatter("{x:g}")
    axes[0].set_title("Speedup")
    axes[1].set_ylim(bottom=0)
    axes[1].set_title("Efficiency")

    for name, color in zip([name for name in sections if name not in EXCLUDED], COLORS):
        axes[2].plot(processes, [run[name] for run in runs], "o-", color=color, linewidth=2,
                     label=name)
    axes[2].set_yscale("log")
    axes[2].set_title("Time per section (s)")
    finish(fig, axes, processes, folder / "strong.png")


def plot_weak(runs, folder):
    processes = [run["processes"] for run in runs]
    times = [run["solver"] for run in runs]
    iteration_times = [run["GMRES solve"] / run["gmres_iterations"] for run in runs]
    dofs_per_process = runs[0]["dofs"] // processes[0]
    fig, axes = make_axes(f"Weak scaling, about {dofs_per_process:,} DoFs per process", 2)

    for label, values, color in [("Solver time", times, COLORS[0]),
                                 ("Time per GMRES iteration", iteration_times, COLORS[1])]:
        axes[0].plot(processes, [values[0] / value for value in values], "o-", color=color,
                     linewidth=2, label=label)
    axes[0].axhline(1.0, linestyle="--", color=GRAY, label="Ideal")
    axes[0].set_ylim(bottom=0)
    axes[0].set_title("Efficiency")

    axes[1].plot(processes, [run["gmres_iterations"] for run in runs], "o-", color=COLORS[0],
                 linewidth=2, label="All time steps")
    axes[1].set_ylim(bottom=0)
    axes[1].set_title("GMRES iterations")
    finish(fig, axes, processes, folder / "weak.png")


def main():
    if len(sys.argv) != 2:
        sys.exit("Usage: python3 plotting/plot_scaling.py results/<jobid>")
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
        plot_strong(strong, serial, list(strong[0])[6:], folder)
    if weak and weak[0]["processes"] == 1:
        plot_weak(weak, folder)


if __name__ == "__main__":
    main()
