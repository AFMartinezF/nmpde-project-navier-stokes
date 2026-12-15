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
The executables will be created into `build` folder.

### 1. Generate the meshes
Run on the terminal the following command
```bash
$ ./mesh-test
```
It will print a summary of the meshes info and save the `mesh-[number].vtk` files.