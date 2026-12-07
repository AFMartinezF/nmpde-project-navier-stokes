#include "Stokes.hpp"

void Stokes::setup(){
  std::cout << "===============================================" << std::endl;
  // Create the mesh
  std::cout << "Initializing the mesh" << std::endl;
  make_channel_mesh_2d(mesh, n_refinements);
  std::cout << "  Number of elements = " << mesh.n_active_cells() << std::endl;
  std::cout << "-----------------------------------------------" << std::endl;

  // Initialize the finite element space
  std::cout << "Initializing the finite element space" << std::endl;

  // Taylor-Hood element: P2 for each of the "dim" velocity components, then P1 for the pressure
  fe = std::make_unique<dealii::FESystem<dim>>(dealii::FE_SimplexP<dim>(2), dim, dealii::FE_SimplexP<dim>(1), 1);
  std::cout << "  DoFs per cell              = " << fe->dofs_per_cell << std::endl;

  // Integration rule on triangles, with 3 points per direction
  quadrature = std::make_unique<dealii::QGaussSimplex<dim>>(3);
  std::cout << "  Quadrature points per cell = " << quadrature->size() << std::endl;
  std::cout << "-----------------------------------------------" << std::endl;

  // Initialize the DoF handler
  std::cout << "Initializing the DoF handler" << std::endl;

  dof_handler.reinit(mesh);
  dof_handler.distribute_dofs(*fe);
  std::cout << "  Number of DoFs = " << dof_handler.n_dofs() << std::endl;
  std::cout << "-----------------------------------------------" << std::endl;

  // Initialize the linear system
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

// NEXT STEP, assemble: uncomment and complete

// void Stokes::assemble(){
//   std::cout << "===============================================" << std::endl;
//
//   std::cout << "  Assembling the linear system" << std::endl;
//
//   // Number of local DoFs for each element
//   const unsigned int dofs_per_cell = fe->dofs_per_cell;
//
//   // Number of quadrature points for each element
//   const unsigned int n_q = quadrature->size();
//
//   dealii::FEValues<dim> fe_values(*fe, *quadrature, dealii::update_values | dealii::update_gradients | dealii::update_JxW_values);
//
//   // Local matrix and vector
//   dealii::FullMatrix<double> cell_matrix(dofs_per_cell, dofs_per_cell);
//   dealii::Vector<double> cell_rhs(dofs_per_cell);
//
//   std::vector<dealii::types::global_dof_index> dof_indices(dofs_per_cell);
//
//   // Reset the global matrix and vector, just in case
//   system_matrix = 0.0;
//   system_rhs = 0.0;
//
//   for (const dealii::DoFHandler<dim>::active_cell_iterator &cell : dof_handler.active_cell_iterators()){
//     fe_values.reinit(cell);
//
//     cell_matrix = 0.0;
//     cell_rhs = 0.0;
//
//     for (unsigned int q = 0; q < n_q; ++q){
//       for (unsigned int i = 0; i < dofs_per_cell; ++i){
//         for (unsigned int j = 0; j < dofs_per_cell; ++j){
//           // The three Stokes terms of the weak form go here
//         }
//       }
//     }
//
//     cell->get_dof_indices(dof_indices);
//
//     system_matrix.add(dof_indices, cell_matrix);
//     system_rhs.add(dof_indices, cell_rhs);
//   }
//
//   // Dirichlet boundary conditions, still to be filled: parabola on the inlet, zero on walls and cylinder
//   std::map<dealii::types::global_dof_index, double> boundary_values;
//   dealii::Functions::ZeroFunction<dim> bc_function;
//
//   std::map<dealii::types::boundary_id, const dealii::Function<dim> *> boundary_functions;
//
//   dealii::VectorTools::interpolate_boundary_values(dof_handler, boundary_functions, boundary_values);
//
//   dealii::MatrixTools::apply_boundary_values(boundary_values, system_matrix, solution, system_rhs, true);
// }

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
