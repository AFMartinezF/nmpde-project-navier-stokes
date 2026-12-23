#include "NavierStokes.hpp"

// Main function.
int
main(int argc, char *argv[])
{
  dealii::Utilities::MPI::MPI_InitFinalize mpi_init(argc, argv, 1);

  constexpr unsigned int dim = 2;
  // Optional arguments, mesh file and output directory, the defaults work from the project root
  const std::string mesh_file_name = argc > 1 ? argv[1] : "mesh/mesh_2D_coarse_0.03_fine_0.01.msh";
  const std::string output_dir     = argc > 2 ? argv[2] : "results";
  const unsigned int r = 1;
  const double T     = 8.0;
  const double dt    = 0.01;
  const double theta = 0.5;
  // Select preconditioner.
  const auto preconditioner_type = Preconditioners::Type::aSIMPLE;

  class InitialVelocity : public Function<dim>
  {
    public:
      InitialVelocity() : Function<dim>(dim+1) {}
      double value(const Point<dim> &, const unsigned int /*component*/) const override
      { return 0.0; }
  };
  InitialVelocity u0;

  const auto nu = [](const Point<dim> & /*p*/) { return 1.0e-3; };
  const auto f  = [](const Point<dim> & /*p*/) -> Tensor<1, dim> { 
    return Tensor<1, dim>();
   };

  NavierStokes<dim> problem(mesh_file_name, r, T, dt, theta, nu, f, u0, preconditioner_type,
                            output_dir);

  problem.setup();
  problem.assemble();
  problem.solve();

  return 0;
}