#include "NavierStokes.hpp"

#include <deal.II/base/multithread_info.h>

// Runs a few time steps on a given mesh and prints how long each part of the solver takes
// Usage: ./benchmark mesh_file dt n_steps
int main(int argc, char *argv[]){
  if (argc != 4){
    std::cerr << "Usage: " << argv[0] << " mesh_file dt n_steps" << std::endl;
    return 1;
  }

  // Use a single thread, so the timings are a true serial reference
  dealii::MultithreadInfo::set_thread_limit(1);

  constexpr unsigned int dim = NavierStokes::dim;

  const std::string mesh_file_name = argv[1];
  const double dt                  = std::stod(argv[2]);
  const int n_steps                = std::stoi(argv[3]);

  if (dt <= 0.0 || n_steps <= 0){
    std::cerr << "dt and n_steps must be positive" << std::endl;
    return 1;
  }

  // Same physical problem as execute.cpp, only the mesh and the time steps change
  const unsigned int r = 1;
  const double theta   = 1.0;
  const double T       = n_steps * dt;

  const dealii::Functions::ZeroFunction<dim> u0(dim + 1);
  const std::function<double(const dealii::Point<dim> &)> nu =
    [](const dealii::Point<dim> &){ return 1.0e-3; };
  const std::function<dealii::Tensor<1, dim>(const dealii::Point<dim> &)> f =
    [](const dealii::Point<dim> &){ return dealii::Tensor<1, dim>(); };

  NavierStokes problem(mesh_file_name, r, T, dt, theta, nu, f, u0);

  problem.setup();
  problem.assemble();
  problem.solve();

  return 0;
}
