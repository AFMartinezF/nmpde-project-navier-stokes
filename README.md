# Navier Stokes Project (#3)
## Organizing the source code
Please place all your sources into the `src` folder.

Binary files must not be uploaded to the repository (including executables).

Mesh files should not be uploaded to the repository. If applicable, upload `gmsh` scripts with suitable instructions to generate the meshes (and ideally a Makefile that runs those instructions). If not applicable, consider uploading the meshes to a different file sharing service, and providing a download link as part of the building and running instructions.

## Compiling
When using the apptainer folder first execute

```bash
$ apptainer shell /path/to/amsc_mk_2025.sif
$ source /u/sw/etc/bash.bashrc
```

To build the executable, make sure you have loaded the needed modules with
```bash
$ module load gcc-glibc dealii
```
Then run the following commands:
```bash
$ mkdir build && cd build
$ cmake ..
$ make
```

## Executing
The executables are created in the `build` folder. Run them from there, since the mesh path is relative (`../mesh/navierStokes2D.msh`).

### `execute`
Solves the 2D Navier-Stokes problem with the mesh `mesh/navierStokes2D.msh`. The parameters (polynomial degree `r`, final time `T`, time step `dt`, `theta`, viscosity `nu`, forcing `f` and initial condition) are set in `src/execute.cpp`, so rebuild with `make` after changing them.
```bash
$ ./execute
```
