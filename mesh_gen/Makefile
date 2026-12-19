
# ==========================================
# Mesh generation Makefile
# ==========================================

DIM ?= 2

# Default mesh parameter pairs (coarse, fine)
PAIRS ?= 5.0 0.5

SCRIPT = mesh_gen/generate_mesh.sh

.PHONY: all mesh clean

all: mesh

# Generate meshes
mesh:
	bash $(SCRIPT) $(DIM) $(PAIRS)

# Remove generated meshes
clean:
	rm -f mesh/*.msh mesh/*.msh2
