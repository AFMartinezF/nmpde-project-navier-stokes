
#!/bin/bash

# Usage:
# ./generate_mesh.sh <dimension> <lc_coarse_1> <lc_fine_1> [<lc_coarse_2> <lc_fine_2> ...]

GEO_FILE="structure.geo"
MESH_DIR="mesh"

# Check arguments
if [ "$#" -lt 3 ] || (( ($# - 1) % 2 != 0 )); then
    echo "Usage: $0 <2|3> <lc_coarse_1> <lc_fine_1> [<lc_coarse_2> <lc_fine_2> ...]"
    exit 1
fi

DIM=$1
shift

# Validate dimension
if [[ "$DIM" != "2" && "$DIM" != "3" ]]; then
    echo "Error: Dimension must be 2 or 3."
    exit 1
fi

# Check geometry file
if [ ! -f "$GEO_FILE" ]; then
    echo "Error: $GEO_FILE not found."
    exit 1
fi

# Check Gmsh installation
if ! command -v gmsh &> /dev/null; then
    echo "Error: Gmsh is not installed or not in PATH."
    exit 1
fi

# Create output directory
mkdir -p "$MESH_DIR"

echo "======================================"
echo "Generating ${DIM}D meshes"
echo "======================================"

# Process each pair
while (( $# >= 2 )); do

    LC_COARSE=$1
    LC_FINE=$2
    shift 2

    # Generate filename
    OUTPUT="${MESH_DIR}/mesh_${DIM}D_coarse_${LC_COARSE}_fine_${LC_FINE}.msh"

    echo ""
    echo "Generating: $OUTPUT"
    echo "lc_coarse = $LC_COARSE"
    echo "lc_fine   = $LC_FINE"

    gmsh "$GEO_FILE" \
        "-${DIM}" \
        -setnumber lc_coarse "$LC_COARSE" \
        -setnumber lc_fine "$LC_FINE" \
        -o "$OUTPUT"

    if [ $? -eq 0 ]; then
        echo "Successfully generated: $OUTPUT"
    else
        echo "ERROR generating: $OUTPUT"
    fi

done

echo ""
echo "======================================"
echo "Mesh generation finished!"
echo "======================================"
