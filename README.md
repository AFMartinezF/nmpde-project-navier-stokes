
# Navier Stokes Project (#3)

## Organizing the source code (temporary)
Please place all your sources into the `src` folder.

Binary files must not be uploaded to the repository (including executables).

Mesh files should not be uploaded to the repository. If applicable, upload `gmsh` scripts with suitable instructions to generate the meshes (and ideally a Makefile that runs those instructions). If not applicable, consider uploading the meshes to a different file sharing service, and providing a download link as part of the building and running instructions.

## Project structure
```text
.
├── CMakeLists.txt
├── common/               shared CMake settings
├── src/                  
│   ├── NavierStokes.hpp/.cpp   the solver
│   ├── execute.cpp             full 2D simulation
│   └── benchmark.cpp           a few time steps, for profiling and scaling tests
├── mesh_gen/             gmsh geometries (2d.geo, 3d.geo) and a Makefile to generate meshes
├── build.sh              cluster build: code and benchmark meshes
├── jobs/                 PBS jobs for the cluster
│   ├── run.pbs                 full 2D and 3D runs with 1 process
│   ├── strong.pbs, weak.pbs    strong and weak scaling
│   └── scaling.sh              settings and runs of the two scaling jobs
├── plotting/             Python scripts for plotting 
└── readme/               images used in this file
```
## Mesh Generation

Meshes are generated in `mesh/` from the geometries in `mesh_gen/`, this requires `gmsh` installed and GNU Make available.

```bash
make -f mesh_gen/Makefile mesh DIM=<2|3> PAIRS="<coarse> <fine>"
```

- `DIM`: mesh dimension, 2 or 3
- `coarse`: distance between points far from the cylinder (and along its axis in 3D).
- `fine`: distance between points around the cylinder.

Examples:

```bash
# 2D mesh used by default, creates mesh/mesh_2D_coarse_0.03_fine_0.01.msh
make -f mesh_gen/Makefile mesh DIM=2 PAIRS="0.03 0.01"

# Two 3D meshes with one command
make -f mesh_gen/Makefile mesh DIM=3 PAIRS="0.1 0.05 0.08 0.04"
```

2D mesh with `coarse` = 0.02 and `fine` = 0.002:

![2D mesh](readme/2dmesh.png)

## Compiling

To execute the code, you need CMake, an MPI compiler, Boost (>=1.72) and deal.II (>=9.3.1) built with UMFPACK and Trilinos. The code is parallel and uses MPI. These could be installed directly on your system, or you can use the Apptainer container `amsc_mk_2025.sif` used on the course labs:

```bash
$ apptainer shell /path/to/amsc_mk_2025.sif
$ source /u/sw/etc/bash.bashrc
$ module load gcc-glibc dealii
```

To build the executable, load the required modules and run the following commands:
```bash
$ mkdir -p build && cd build
$ cmake .. && make
$ cd ..
```

## Executing
The executables are created in the `build` folder. All of them run in parallel with `mpirun -n <processes>`. Each process uses 1 thread, set `OMP_NUM_THREADS=1` so the linear algebra libraries do the same. Run them from the project root.

```bash
$ export OMP_NUM_THREADS=1
$ mpirun -n 4 ./build/execute [mesh_file] [output_dir]
```

### `execute`
Solves the 2D Navier-Stokes problem. The `.vtu` files, the `.pvd` file and `forces.csv` are saved in the output directory.
```bash
$ ./build/execute [mesh_file] [output_dir]
```

### `benchmark`
Solves the same 2D problem for a few time steps and prints the wall time of each section. The output files are saved in the current directory.
```bash
$ mkdir -p results/benchmark && cd results/benchmark
$ mpirun -n 4 ../../build/benchmark ../../mesh/mesh_2D_coarse_0.03_fine_0.01.msh 0.01 10
```

`benchmark_3d` is the same program for the 3D problem and 3D meshes.

### `jobs/run.pbs`
Measures the total time and the time of each section on the cluster with 1 process, with a 2D and a 3D mesh. It also compiles the code. Generate the two meshes, submit the job, and create the plot when it finishes:
```bash
make -f mesh_gen/Makefile mesh DIM=2 PAIRS="0.015 0.005"
make -f mesh_gen/Makefile mesh DIM=3 PAIRS="0.06 0.03"
qsub jobs/run.pbs
python3 plotting/plot_profile.py results/<jobid>
```
The plots are saved as `results/<jobid>/profile.png` and `results/<jobid>/profile_parts.png`. To see the same plots for any other run, also with more processes, give its log. With several logs they are compared:
```bash
python3 plotting/plot_profile.py results/<strong jobid>/2D/strong-serial.log results/<strong jobid>/2D/strong-n16.log
```

### `jobs/strong.pbs` and `jobs/weak.pbs`
Measure how the time changes with more processes. They only run `benchmark` and `benchmark_3d` with different inputs, the solver is not modified.

- **Strong scaling**: the same 2D and 3D meshes with 1 to 32 processes, for the first 50 and 20 time steps. It also runs the serial code with the same mesh and steps to measure T*, used in the speedup.
- **Weak scaling**: 2D meshes with 1, 4 and 16 processes, each mesh has 4 times more cells than the previous one, so each process has about 19,000 DoFs.

The serial code is in the branch `serial-implementation`. The strong scaling needs it in a folder next to this one, create it only once:
```bash
git worktree add ../nmpde-serial serial-implementation
```

Generate the meshes and submit the jobs from the project root. The queue runs only one job of each user at a time, the second one waits:
```bash
./build.sh
make -f mesh_gen/Makefile mesh DIM=3 PAIRS="0.06 0.03"
qsub jobs/strong.pbs
qsub jobs/weak.pbs
```

Create the plots when the jobs finish:
```bash
python3 plotting/plot_scaling.py results/<strong jobid>/2D
python3 plotting/plot_scaling.py results/<strong jobid>/3D
python3 plotting/plot_scaling.py results/<weak jobid>/2D
```
Each folder gets `strong.png` or `weak.png`, and `scaling.csv` with all the times. The cases that ran are listed in `results/<jobid>/run.log`. To change the meshes, time steps or numbers of processes, edit the settings at the top of `jobs/scaling.sh`.

### `plotting/plot_forces.py`
Requires Python 3 and Matplotlib. Plots the drag coefficient (Cd) and lift coefficient (Cl) over time using the `forces.csv` file generated by the simulation.

From the project root directory, run:
```bash
python3 plotting/plot_forces.py results/forces.csv --output results/forces.png
```
The resulting plot is saved as `results/forces.png`.

