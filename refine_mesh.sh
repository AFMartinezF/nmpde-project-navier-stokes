#!/bin/bash
# Creates finer versions of a mesh, each one has 4 times more cells in 2D and 8 times more in 3D
# Run on the login node, outside the container:  ./refine_mesh.sh mesh/navierStokes2D.msh 2
# Results go to  results/meshes/<name>-r0.msh (original), <name>-r1.msh, <name>-r2.msh ...

# Stop at the first error
set -e

if [ $# -ne 2 ]; then
  echo "Usage: $0 mesh_file n_refinements"
  exit 1
fi

MESH="$1"
N_REFINEMENTS="$2"
NAME="$(basename "$MESH" .msh)"
OUTDIR="$(dirname "$0")/results/meshes"

mkdir -p "$OUTDIR"
cp "$MESH" "$OUTDIR/$NAME-r0.msh"

# Each mesh is made from the previous one, msh2 is the format of the original mesh
for ((i = 1; i <= N_REFINEMENTS; i++)); do
  gmsh "$OUTDIR/$NAME-r$((i - 1)).msh" -refine -format msh2 -o "$OUTDIR/$NAME-r$i.msh" -v 1
  echo "Created $OUTDIR/$NAME-r$i.msh"
done
