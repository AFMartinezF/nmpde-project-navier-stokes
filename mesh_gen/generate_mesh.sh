#!/bin/bash

# Usage:
# ./generate_mesh.sh <dimension> <lc_coarse_1> <lc_fine_1> [...]

if [ "$#" -lt 3 ] || (( ($# - 1) % 2 != 0 )); then
    echo "Usage: $0 <2|3> <lc_coarse_1> <lc_fine_1> [...]"
    exit 1
fi

DIM=$1
shift

# Select geometry file based on dimension
case "$DIM" in
    2) GEO_FILE="mesh_gen/2d.geo" ;;
    3) GEO_FILE="mesh_gen/3d.geo" ;;
    *)
        echo "Error: Dimension must be 2 or 3."
        exit 1
        ;;
esac

MESH_DIR="mesh"

if [ ! -f "$GEO_FILE" ]; then
    echo "Error: Geometry file not found: $GEO_FILE"
    exit 1
fi

command -v gmsh >/dev/null 2>&1 || {
    echo "Error: Gmsh is not installed."
    exit 1
}

mkdir -p "$MESH_DIR"

while (( $# >= 2 )); do

    LC_COARSE=$1
    LC_FINE=$2
    shift 2

    OUTPUT="${MESH_DIR}/mesh_${DIM}D_coarse_${LC_COARSE}_fine_${LC_FINE}.msh"

    echo "Generating $OUTPUT"

    if gmsh "$GEO_FILE" \
        "-${DIM}" \
        -setnumber lc_coarse "$LC_COARSE" \
        -setnumber lc_fine "$LC_FINE" \
        -o "$OUTPUT"; then
        echo "Successfully generated $OUTPUT"
    else
        echo "Failed to generate $OUTPUT"
    fi

done

echo "Mesh generation finished."