#ifndef STOKES_HPP
#define STOKES_HPP

#include <deal.II/base/quadrature_lib.h>

#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping_fe.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_in.h>
#include <deal.II/grid/grid_out.h>
#include <deal.II/grid/tria.h>

#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/precondition.h>
#include <deal.II/lac/solver_cg.h>
#include <deal.II/lac/solver_gmres.h>
#include <deal.II/lac/sparse_matrix.h>
#include <deal.II/lac/vector.h>

#include <deal.II/numerics/data_out.h>
#include <deal.II/numerics/matrix_tools.h>
#include <deal.II/numerics/vector_tools.h>

#include <filesystem>
#include <fstream>
#include <iostream>

/**
 * Class managing the differential problem
 */
class Stokes{
public:
  // Physical dimension (1D, 2D, 3D)
  static constexpr unsigned int dim = 3;

  // Constructor
  Stokes(const std::string &mesh_file_name_,
                    const unsigned int &r_,
                    const std::function<double(const dealii::Point<dim> &)> &mu_,
                    const std::function<double(const dealii::Point<dim> &)> &sigma_,
                    const std::function<double(const dealii::Point<dim> &)> &f_)
    : mesh_file_name(mesh_file_name_), r(r_), mu(mu_), sigma(sigma_), f(f_){}

  // Initialization
  void setup();

  // System assembly
  void assemble();

  // System solution
  void solve();

  // Output
  void output() const;

  // Compute the error against a given exact solution
  double compute_error(const dealii::VectorTools::NormType &norm_type, const dealii::Function<dim> &exact_solution) const;

protected:
  // Name of the mesh
  const std::string mesh_file_name;

  // Polynomial degree
  const unsigned int r;

  // Diffusion coefficient
  std::function<double(const dealii::Point<dim> &)> mu;

  // Reaction coefficient
  std::function<double(const dealii::Point<dim> &)> sigma;

  // Forcing term
  std::function<double(const dealii::Point<dim> &)> f;

  // Triangulation
  dealii::Triangulation<dim> mesh;

  // Finite element space
  std::unique_ptr<dealii::FiniteElement<dim>> fe;

  // Quadrature formula
  std::unique_ptr<dealii::Quadrature<dim>> quadrature;

  // Quadrature formula for boundary integrals
  std::unique_ptr<dealii::Quadrature<dim - 1>> quadrature_boundary;

  // DoF handler
  dealii::DoFHandler<dim> dof_handler;

  // Sparsity pattern
  dealii::SparsityPattern sparsity_pattern;

  // System matrix
  dealii::SparseMatrix<double> system_matrix;

  // System right-hand side
  dealii::Vector<double> system_rhs;

  // System solution
  dealii::Vector<double> solution;
};

#endif
