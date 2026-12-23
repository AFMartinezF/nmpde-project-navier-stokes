#!/bin/bash
# Compiles the MPI version in build/ and the original serial version in build-serial/build/
# Run on the login node, outside the container:  ./build.sh

set -e
cd "$(dirname "$0")"

# Last commit with the serial code, used as the reference time T* of the speedup
SERIAL_COMMIT=948c399

mkdir -p build-serial
git archive "$SERIAL_COMMIT" | tar -x -C build-serial

# Generate the scaling meshes, each one has about 4 times more cells than the previous one
# gmsh is needed on the login node
if [ ! -f mesh/mesh_2D_coarse_0.0075_fine_0.0025.msh ]; then
  make -f mesh_gen/Makefile mesh DIM=2 PAIRS="0.03 0.01 0.015 0.005 0.0075 0.0025"
fi

apptainer exec --cleanenv ~/amsc_mk_2025.sif bash -c \
  "source /u/sw/etc/profile.d/mk.sh && module load gcc-glibc dealii &&
  cmake -S build-serial -B build-serial/build && make -C build-serial/build -j4 benchmark &&
  cmake -S . -B build && make -C build -j4"
