#include "Stokes.hpp"

// Main function
int main(int /*argc*/, char * /*argv*/[]){
  constexpr unsigned int dim = Stokes::dim;

  const std::string mesh_filename = "../mesh/mesh-cube-20.msh";
  const unsigned int degree = 1;

  const std::function<double(const dealii::Point<dim> &)> mu = [](const dealii::Point<dim> &p){
    if (p[0] < 0.5) return 100.0;
    else return 1.0;
  };

  const std::function<double(const dealii::Point<dim> &)> f = [](const dealii::Point<dim> & /*p*/){ return 1.0; };
  const std::function<double(const dealii::Point<dim> &)> sigma = [](const dealii::Point<dim> & /*p*/){ return 1.0; };

  Stokes problem(mesh_filename, degree, mu, sigma, f);

  problem.setup();
  problem.assemble();
  problem.solve();
  problem.output();

  return 0;
}
