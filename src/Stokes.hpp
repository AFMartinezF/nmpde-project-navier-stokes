#ifndef STOKES_HPP
#define STOKES_HPP

#include <deal.II/base/quadrature_lib.h>
#include <deal.II/base/timer.h>

#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/fe_values.h>

#include <deal.II/grid/tria.h>

#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/sparse_direct.h>
#include <deal.II/lac/sparse_matrix.h>
#include <deal.II/lac/vector.h>

#include <deal.II/numerics/data_out.h>
#include <deal.II/numerics/matrix_tools.h>
#include <deal.II/numerics/vector_tools.h>

#include <fstream>
#include <iostream>

#include "ChannelMesh.hpp"

/**
 * Class solving the steady Stokes problem on the 2D benchmark channel
 */
class Stokes{
public:
  // Physical dimension, this problem is 2D
  static constexpr unsigned int dim = 2;

  // Constructor, receives the number of mesh refinements and the viscosity
  Stokes(const unsigned int n_refinements_, const double nu_)
    : n_refinements(n_refinements_), nu(nu_){}

  // Creates the mesh, numbers the unknowns and prepares the empty linear system
  void setup();

  // Fills the matrix and right-hand side using the weak form
  void assemble();

  // Solves the linear system
  void solve();

  // Writes the solution to a file for ParaView
  void output() const;

protected:
  // How many times the mesh is refined, each time the cells become half as large
  const unsigned int n_refinements;

  // Kinematic viscosity
  const double nu;

  // Triangles covering the channel
  dealii::Triangulation<dim> mesh;

  // Functions used on each triangle (velocity and pressure)
  std::unique_ptr<dealii::FiniteElement<dim>> fe;

  // Points and weights used to compute integrals on a triangle
  std::unique_ptr<dealii::Quadrature<dim>> quadrature;

  // Gives a number to every unknown
  dealii::DoFHandler<dim> dof_handler;

  // Positions of the matrix entries that can be non-zero
  dealii::SparsityPattern sparsity_pattern;

  // Matrix of the linear system
  dealii::SparseMatrix<double> system_matrix;

  // Right-hand side of the linear system
  dealii::Vector<double> system_rhs;

  // Solution of the linear system, velocity and pressure values
  dealii::Vector<double> solution;
};

#endif
