"""Plot the two cylinder force coefficients from one or more ns2d runs."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    # Create a parser to handle command-line arguments
    parser = argparse.ArgumentParser(description=__doc__)

    # Specify one or more CSV files containing the simulation results
    parser.add_argument("files", nargs="+", type=Path, help="forces.csv files")

    # Choose which convention to use for the drag and lift coefficients
    parser.add_argument("--convention", choices=("project", "dfg"), default="project")

    # Specify the starting time for the plots, allowing initial transients to be excluded
    parser.add_argument("--from-time", type=float, default=0.0, help="first time in seconds")

    # Specify the filename and location of the output figure
    parser.add_argument("--output", type=Path, default=Path("forces.png"))

    # Read the command-line arguments
    args = parser.parse_args()

    # Determine which CSV columns to read based on the selected convention
    suffix = "DFG" if args.convention == "dfg" else "project"

    # Create two vertically stacked plots sharing the same time axis
    # Top plot: Drag coefficient
    # Bottom plot: Lift coefficient
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(9, 6), constrained_layout=True)

    # Iterate over each CSV file to compare multiple simulations
    for path in args.files:

        # Read the CSV file and keep only rows at or after the specified starting time
        with path.open(newline="") as stream:
            rows = [r for r in csv.DictReader(stream) if float(r["time"]) >= args.from_time]

        # Stop execution if no data remains after filtering
        if not rows:
            parser.error(f"{path} has no samples at or after {args.from_time} s")

        # Extract the simulation time for each time step
        t = [float(r["time"]) for r in rows]

        # Create a legend label using the folder name and reference Reynolds number
        label = f"{path.parent.name} (reference Re = {float(rows[0]['Re_ref']):g})"

        # Plot the drag and lift coefficients against time
        # First iteration:  axes[0] and CD
        # Second iteration: axes[1] and CL
        for axis, key in zip(axes, ("CD", "CL")):

            # Extract the corresponding coefficient from the CSV file
            # Example column names: CD_project, CL_project, CD_DFG, CL_DFG
            axis.plot(t, [float(r[f"{key}_{suffix}"]) for r in rows], lw=1.3, label=label)

    # Set the vertical axis labels for both plots
    axes[0].set_ylabel(r"Drag coefficient $C_D$")
    axes[1].set_ylabel(r"Lift coefficient $C_L$")

    axes[1].set_xlabel("Time [s]")

    # Set the figure title according to the selected convention
    axes[0].set_title(f"Cylinder forces ({args.convention.upper()} convention)")

    # Display the legend in the upper plot without a surrounding frame
    axes[0].legend(frameon=False)

    # Add a light grid to both plots for readability
    for axis in axes:
        axis.grid(alpha=0.22)
        
    args.output.parent.mkdir(parents=True, exist_ok=True) # Create the output directory if it does not already exist
    fig.savefig(args.output, dpi=180) # Save the figure with a resolution of 180 dots per inch
    plt.close(fig) # Close the figure to release memory

# Run the main function when the script is executed directly
if __name__ == "__main__":
    main()