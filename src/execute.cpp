#include "NavierStokes.hpp"

// Runs the full 2D simulation
// Usage: ./execute [mesh_file] [output_dir]
int main(int argc, char *argv[]){
  // Start MPI, it is closed automatically at the end, each process uses 1 thread
  dealii::Utilities::MPI::MPI_InitFinalize mpi_init(argc, argv, 1);

  constexpr unsigned int dim = 2;

  // Optional arguments, mesh file and output directory, the defaults work from the project root
  const std::string mesh_file_name = argc > 1 ? argv[1] : "mesh/mesh_2D_coarse_0.01_fine_0.005.msh";
  const std::string output_dir     = argc > 2 ? argv[2] : "results";

  // Simulation parameters
  const unsigned int r = 1;
  const double T       = 8.0;
  const double dt      = 0.0025;;
  const double theta   = 0.5;
  const bool steady    = false;
  const Preconditioners::Type preconditioner_type = Preconditioners::Type::aSIMPLE;

  // Initial condition, zero velocity and pressure
  const dealii::Functions::ZeroFunction<dim> u0(dim + 1);

  // Kinematic viscosity
  const std::function<double(const dealii::Point<dim> &)> nu =
    [](const dealii::Point<dim> &){ return 1.0e-3; };

  // Body force, zero in all directions
  const std::function<dealii::Tensor<1, dim>(const dealii::Point<dim> &)> f =
    [](const dealii::Point<dim> &){ return dealii::Tensor<1, dim>(); };

  NavierStokes<dim> problem(mesh_file_name, steady, r, T, dt, theta, nu, f, u0, preconditioner_type,
                            output_dir);

  problem.setup();
  problem.assemble();
  problem.solve();

  return 0;
}
