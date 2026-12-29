"""Plot cylinder force coefficients and archive the first input CSV alongside the figure."""

import argparse
import csv
import shutil
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# This file lives in <project root>/plotting/plot_forces.py.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"


def project_path(value):
    """Resolve relative arguments from the project root and keep absolute paths."""
    return PROJECT_ROOT / Path(value).expanduser()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "files", nargs="*", type=project_path, default=[RESULTS_DIR / "forces.csv"],
        help="CSV paths relative to the project root (default: results/forces.csv)",
    )
    parser.add_argument(
        "--from-time", type=float, default=0.0, help="first time to plot in seconds",
    )
    parser.add_argument(
        "--output", type=project_path, default=RESULTS_DIR / "forces.png",
        help="output base path relative to the project root (default: results/forces.png)",
    )
    args = parser.parse_args()

    for path in args.files:
        if not path.is_file():
            parser.error(f"Cannot find input CSV: {path}")

    # Plot drag and lift on separate axes with a shared time axis.
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(9, 6), constrained_layout=True)
    for path in args.files:
        print(f"Reading {path}")
        with path.open(newline="") as stream:
            rows = [r for r in csv.DictReader(stream) if float(r["time"]) >= args.from_time]

        if not rows:
            parser.error(f"{path} has no samples at or after {args.from_time} s")

        t = [float(r["time"]) for r in rows]
        label = f"{path.parent.name} (reference Re = {float(rows[0]['Re_ref']):g})"
        for axis, key in zip(axes, ("CD", "CL")):
            axis.plot(t, [float(r[f"{key}_project"]) for r in rows], lw=1.3, label=label)

    axes[0].set_ylabel(r"Drag coefficient $C_D$")
    axes[1].set_ylabel(r"Lift coefficient $C_L$")
    axes[1].set_xlabel("Time [s]")
    axes[0].set_title("Cylinder forces")
    axes[0].legend(frameon=False)
    for axis in axes:
        axis.grid(alpha=0.22)

    # Use the same timestamp and optional counter for both output files.
    output_dir = args.output.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    filename = f"{args.output.stem}_{timestamp}"
    image_path = output_dir / f"{filename}.png"
    csv_path = output_dir / f"{filename}.csv"

    counter = 1
    while image_path.exists() or csv_path.exists():
        image_path = output_dir / f"{filename}_{counter}.png"
        csv_path = output_dir / f"{filename}_{counter}.csv"
        counter += 1

    fig.savefig(image_path, dpi=180)
    plt.close(fig)

    # Archive the complete first CSV, even when --from-time filters the plot.
    shutil.copy2(args.files[0], csv_path)
    print(f"Figure saved to {image_path}")
    print(f"CSV saved to {csv_path}")


if __name__ == "__main__":
    main()
