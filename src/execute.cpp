#include "NavierStokes.hpp"

// Main function.
int
main(int argc, char *argv[])
{
  dealii::Utilities::MPI::MPI_InitFinalize mpi_init(argc, argv, 1);

 constexpr unsigned int dim = NavierStokes::dim;

  const std::string  mesh_file_name = "../mesh/navierStokes2D.msh";
  const unsigned int r              = 1;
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

  NavierStokes problem(mesh_file_name, r, T, dt, theta, nu, f, u0, preconditioner_type);

  problem.setup();
  problem.assemble();
  problem.solve();

  return 0;
}