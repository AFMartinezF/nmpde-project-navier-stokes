#include "Stokes.hpp"

// Main function
int main(){
  // Kinematic viscosity of the benchmark
  const double nu = 0.001;

  // Run on the three meshes, each one with cells half as large as the previous
  for (unsigned int n_refinements = 0; n_refinements < 3; ++n_refinements){
    Stokes problem(n_refinements, nu);

    problem.setup();
    // problem.assemble();
    // problem.solve();
    // problem.output();
  }

  return 0;
}
