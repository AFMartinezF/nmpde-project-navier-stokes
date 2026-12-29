"""Plot the project and DFG coefficients in two PNGs and archive the first run."""
import argparse
import csv
import math
import shutil
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

# Install in the project's plotting/ directory. Absolute paths also work.
ROOT = Path(__file__).resolve().parents[1]
FIELDS = ("time", "Re_ref", "FD", "FL", "CD_project", "CL_project", "CD_DFG", "CL_DFG")


def project_path(value):
    return ROOT / Path(value).expanduser()


def read_run(path, legacy):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        columns = set(reader.fieldnames or [])
        full = set(FIELDS) <= columns
        if not full and not (legacy and columns == set(FIELDS[:6])):
            raise ValueError(f"{path}: expected {','.join(FIELDS)}. For an older six-column "
                             "2D-3 file with D=0.1 and U_ref=rho=1, use --legacy-2d.")
        rows = []
        for line, row in enumerate(reader, 2):
            if not full:
                # The old *_project labels were used for both conventions.
                # Reconstruct from the forces only for the specified 2D-3 case.
                for name, force in (("CD", "FD"), ("CL", "FL")):
                    value = float(row[force])
                    row[name + "_project"] = f"{10 * value:.12g}"
                    row[name + "_DFG"] = f"{20 * value:.12g}"
            if not all(math.isfinite(float(row[k])) for k in FIELDS):
                raise ValueError(f"{path}, row {line}: non-finite value")
            rows.append(row)
    if not rows:
        raise ValueError(f"No data in {path}")
    if not full:
        print(f"{path}: reconstructed both conventions from FD and FL for DFG 2D-3.")
    return rows, full


def draw(runs, convention, target):
    color = "#166099" if convention == "project" else "#087663"
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(9, 6), constrained_layout=True)
    label = "Project" if convention == "project" else "DFG benchmark"
    title = f"Cylinder forces  /  {label}"
    if len(runs) == 1:
        title += f"  ·  Reference Re = {float(runs[0][1][0]['Re_ref']):g}"
    fig.suptitle(title, x=0.51, fontsize=15, fontweight="semibold", color="#172D42")
    for ax, key, name, symbol in zip(axes, ("CD", "CL"), ("Drag", "Lift"), ("D", "L")):
        ax.set_ylabel(name + r" coefficient $C_{" + symbol + "}$", fontsize=11)
        ax.grid(axis="both", color="#DFE6EB", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.axhline(0, color="#93A5B5", linewidth=0.85)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
        ax.margins(x=0.015, y=0.1)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("bottom", "left"):
            ax.spines[side].set_color("#A3B1BD")
        for path, rows in runs:
            t = [float(row["time"]) for row in rows]
            y = [float(row[f"{key}_{convention}"]) for row in rows]
            i = max(range(len(y)), key=y.__getitem__)
            legend = f"{path.parent.name}/{path.stem} (Re = {float(rows[0]['Re_ref']):g})"
            line, = ax.plot(t, y, lw=1.65, label=legend, color=color if len(runs) == 1 else None)
            print(f"{path.name}  {key}_{convention} max = {y[i]:.8g} at t = {t[i]:g} s")
            if len(runs) == 1:
                ax.plot(t[i], y[i], "o", ms=5, color=line.get_color())
                ax.set_title(f"Maximum {y[i]:.5f} at {t[i]:g} s", fontsize=10,
                             loc="right", color=color, pad=6)
    if len(runs) > 1:
        axes[0].legend(frameon=False, fontsize=9, loc="lower center", bbox_to_anchor=(0.5, 1))
    axes[1].set_xlabel("Time [s]", fontsize=11)
    fig.savefig(target, dpi=180, facecolor="white")
    plt.close(fig)
    print(f"Saved {target}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="*", type=project_path, default=[ROOT / "results/forces.csv"])
    parser.add_argument("--from-time", type=float, default=0.0, help="first plotted time in seconds")
    parser.add_argument("--output", type=project_path, default=ROOT / "results/forces.png",
                        help="base output name, relative to the project root or absolute")
    parser.add_argument("--legacy-2d", action="store_true",
                        help="convert old six-column 2D-3 data using D=0.1 and U_ref=rho=1")
    args = parser.parse_args()
    runs = []
    try:
        for path in args.files:
            rows, full = read_run(path, args.legacy_2d)
            if not runs:
                archive, copy_original = rows, full
            selected = [row for row in rows if float(row["time"]) >= args.from_time]
            if not selected:
                parser.error(f"{path} has no samples at or after {args.from_time} s")
            runs.append((path, selected))
    except (OSError, ValueError, TypeError, csv.Error) as exc:
        parser.error(str(exc))

    dest = args.output.parent
    dest.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    base = f"{args.output.stem}_{stamp}"
    counter = 0
    while True:
        stem = f"{base}_{counter}" if counter else base
        project, dfg, saved = [dest / (stem + ext) for ext in ("_project.png", "_DFG.png", ".csv")]
        if not any(path.exists() for path in (project, dfg, saved)):
            break
        counter += 1
    draw(runs, "project", project)
    draw(runs, "DFG", dfg)
    # Archive all times of the first input, including those before --from-time.
    if copy_original:
        shutil.copy2(args.files[0], saved)
    else:
        with saved.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(archive)
    print(f"Saved {saved}")


if __name__ == "__main__":
    main()
