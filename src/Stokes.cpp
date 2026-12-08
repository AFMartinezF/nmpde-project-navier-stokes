#include "Stokes.hpp"

#include <deal.II/base/function.h>

#include <cmath>

class InletVelocity : public dealii::Function<Stokes::dim>{
public:
  InletVelocity() : dealii::Function<Stokes::dim>(Stokes::dim + 1){}

  double value(const dealii::Point<Stokes::dim> &p, const unsigned int component) const override{
    const double max_velocity = 0.3;
    if (component == 0) return 4.0 * max_velocity * p[1] * (Channel::height - p[1]) / (Channel::height * Channel::height);
    return 0.0;
  }
};

void Stokes::setup(){
  std::cout << "===============================================" << std::endl;
  // Create the mesh
  std::cout << "Initializing the mesh" << std::endl;
  make_channel_mesh_2d(mesh, n_refinements);
  std::cout << "  Number of elements = " << mesh.n_active_cells() << std::endl;
  std::cout << "-----------------------------------------------" << std::endl;

  std::cout << "Initializing the finite element space" << std::endl;
  // Taylor-Hood element: P2 for each of the velocity components, P1 for the pressure
  fe = std::make_unique<dealii::FESystem<dim>>(dealii::FE_SimplexP<dim>(2), dim, dealii::FE_SimplexP<dim>(1), 1);
  std::cout << "  DoFs per cell              = " << fe->dofs_per_cell << std::endl;

  // Integration rule on triangles, with accuracy level of 3
  quadrature = std::make_unique<dealii::QGaussSimplex<dim>>(3);
  std::cout << "  Quadrature points per cell = " << quadrature->size() << std::endl;
  std::cout << "-----------------------------------------------" << std::endl;

  std::cout << "Initializing the DoF handler" << std::endl;
  dof_handler.reinit(mesh);
  dof_handler.distribute_dofs(*fe);
  std::cout << "  Number of DoFs = " << dof_handler.n_dofs() << std::endl;
  std::cout << "-----------------------------------------------" << std::endl;

  std::cout << "Initializing the linear system" << std::endl;
  std::cout << "  Initializing the sparsity pattern" << std::endl;
  dealii::DynamicSparsityPattern dsp(dof_handler.n_dofs());
  dealii::DoFTools::make_sparsity_pattern(dof_handler, dsp);
  sparsity_pattern.copy_from(dsp);

  std::cout << "  Initializing the system matrix" << std::endl;
  system_matrix.reinit(sparsity_pattern);

  std::cout << "  Initializing the system right-hand side" << std::endl;
  system_rhs.reinit(dof_handler.n_dofs());
  std::cout << "  Initializing the solution vector" << std::endl;
  solution.reinit(dof_handler.n_dofs());
}

void Stokes::assemble(){
  std::cout << "-----------------------------------------------" << std::endl;
  std::cout << "  Assembling the linear system" << std::endl;

  // Make a calculator for each triangle element given its dofs and quadrature points. Updates values, gradients and weights
  const unsigned int dofs_per_cell = fe->dofs_per_cell;
  const unsigned int n_q = quadrature->size();
  dealii::FEValues<dim> fe_values(*fe, *quadrature, dealii::update_values | dealii::update_gradients | dealii::update_JxW_values);

  const dealii::FEValuesExtractors::Vector velocity(0);
  const dealii::FEValuesExtractors::Scalar pressure(dim);

  // Initialize a 15x15 matrix with the integrals for each dof and 15x1 vector for the r.h.s.
  dealii::FullMatrix<double> cell_matrix(dofs_per_cell, dofs_per_cell);
  dealii::Vector<double> cell_rhs(dofs_per_cell);
  std::vector<dealii::types::global_dof_index> dof_indices(dofs_per_cell);
  system_matrix = 0.0;
  system_rhs = 0.0;

  // Loop over the triangles of the mesh
  for (const dealii::DoFHandler<dim>::active_cell_iterator &cell : dof_handler.active_cell_iterators()){
    fe_values.reinit(cell); // Point calculator to the current triangle

    cell_matrix = 0.0;
    cell_rhs = 0.0;

    for (unsigned int q = 0; q < n_q; ++q){
      for (unsigned int i = 0; i < dofs_per_cell; ++i){
        for (unsigned int j = 0; j < dofs_per_cell; ++j){
        // Computes the integrals: ∫ ν ∇u:∇v, −∫ p div v and −∫ q div u
        // JxW(q) is the weight adapted to the size of this particular triangle
          cell_matrix(i, j) += nu * dealii::scalar_product(fe_values[velocity].gradient(i, q), fe_values[velocity].gradient(j, q)) * fe_values.JxW(q);
          cell_matrix(i, j) -= fe_values[velocity].divergence(i, q) * fe_values[pressure].value(j, q) * fe_values.JxW(q);
          cell_matrix(i, j) -= fe_values[pressure].value(i, q) * fe_values[velocity].divergence(j, q) * fe_values.JxW(q);
        }
      }
    }

    // Save the global numbers of the dofs of this triangle and add them into the global system
    cell->get_dof_indices(dof_indices);
    system_matrix.add(dof_indices, cell_matrix);
    system_rhs.add(dof_indices, cell_rhs);
  }

  dealii::Vector<double> test_x(dof_handler.n_dofs());
  dealii::Vector<double> test_y(dof_handler.n_dofs());
  for (unsigned int k = 0; k < dof_handler.n_dofs(); ++k){
    test_x[k] = std::sin(k);
    test_y[k] = std::cos(k);
  }
  const double symmetry_error = std::abs(system_matrix.matrix_scalar_product(test_x, test_y) - system_matrix.matrix_scalar_product(test_y, test_x));
  std::cout << "  CHECK symmetry error       = " << symmetry_error << std::endl;

  const InletVelocity inlet_velocity;
  const dealii::Functions::ZeroFunction<dim> zero_velocity(dim + 1);

  // Assign boundary conditions to inlet, outlet and walls
  std::map<dealii::types::boundary_id, const dealii::Function<dim> *> boundary_functions;
  boundary_functions[Channel::inlet] = &inlet_velocity;
  boundary_functions[Channel::cylinder] = &zero_velocity;
  boundary_functions[Channel::walls] = &zero_velocity;

  // Computes the actual boundary values
  std::map<dealii::types::global_dof_index, double> boundary_values;
  dealii::VectorTools::interpolate_boundary_values(dof_handler, boundary_functions, boundary_values, fe->component_mask(velocity));
  dealii::MatrixTools::apply_boundary_values(boundary_values, system_matrix, solution, system_rhs, true);

  double largest_value = 0.0;
  for (const std::pair<const dealii::types::global_dof_index, double> &entry : boundary_values) largest_value = std::max(largest_value, entry.second);
  std::cout << "  CHECK forced values        = " << boundary_values.size() << std::endl;
  std::cout << "  CHECK largest forced value = " << largest_value << std::endl;
  std::cout << "  CHECK right-hand side norm = " << system_rhs.l2_norm() << std::endl;
}

// LATER, solve: uncomment and complete

// void Stokes::solve(){
//   std::cout << "===============================================" << std::endl;
//
//   std::cout << "  Solving the linear system" << std::endl;
//
//   // The direct solver goes here
// }

// LATER, output: uncomment and complete

// void Stokes::output() const{
//   std::cout << "===============================================" << std::endl;
//
//   dealii::DataOut<dim> data_out;
//
//   // Still to be adapted: separate names for velocity and pressure
//   data_out.add_data_vector(dof_handler, solution, "solution");
//   data_out.build_patches();
//
//   // One output file for each mesh
//   const std::string output_file_name = "stokes-" + std::to_string(n_refinements) + ".vtk";
//   std::ofstream output_file(output_file_name);
//   data_out.write_vtk(output_file);
//
//   std::cout << "Output written to " << output_file_name << std::endl;
//
//   std::cout << "===============================================" << std::endl;
// }
