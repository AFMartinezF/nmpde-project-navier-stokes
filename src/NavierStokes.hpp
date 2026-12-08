#ifndef NAVIER_STOKES_HPP
#define NAVIER_STOKES_HPP

#include <deal.II/base/quadrature_lib.h>
#include <deal.II/base/table.h>

#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_renumbering.h>
#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping_fe.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_in.h>
#include <deal.II/grid/grid_out.h>
#include <deal.II/grid/tria.h>

#include <deal.II/lac/block_sparsity_pattern.h>
#include <deal.II/lac/block_sparse_matrix.h>
#include <deal.II/lac/block_vector.h>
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
#include <map>

/* ==================== DONE THUS FAR ==================== */

using namespace dealii;

/**
 * Class managing the differential problem.
 */
class NavierStokes
{
public:
  // Physical dimension (1D, 2D, 3D)
  static constexpr unsigned int dim = 2;

  // Constructor.
  NavierStokes(const std::string  &mesh_file_name_,
                    const unsigned int &r_,
                    const double &T_,
                    const double &dt_,
                    const double &theta_,
                    const std::function<double(const Point<dim> &)> &nu_,
                    const std::function<Tensor<1, dim>(const Point<dim> &)> &f_,
                    const Function<dim> &u0_)
    : mesh_file_name(mesh_file_name_)
    , r(r_)
    , T(T_)
    , dt(dt_)
    , theta(theta_)
    , nu(nu_)
    , f(f_)
    , u0(u0_)
  {}

  // Initialization.
  void
  setup();

  // System assembly.
  void
  assemble();

  // System solution.
  void
  solve();

  // Output.
  void
  output() const;

  // Compute the error against a given exact solution.
  double
  compute_error(const VectorTools::NormType &norm_type,
                const Function<dim>         &exact_solution) const;

protected:
  // Name of the mesh.
  const std::string mesh_file_name;

  // Pressure degree. (Taylor Hoods)
  const unsigned int r;

  const double T, dt, theta;
  double time = 0.0;
  BlockVector<double> solution_old;

  // Viscosity coefficient.
  std::function<double(const Point<dim> &)> nu;

  // Forcing term.
  std::function<Tensor<1, dim>(const Point<dim> &)> f;

  // Initial condition.
  const Function<dim> &u0;

  // Inflow boundary function
  class InletVelocity : public Function<dim>
  {
  public:
    InletVelocity() : Function<dim>(dim + 1) {}

    double value(const Point<dim> &p, const unsigned int component) const override
    {
      constexpr double Um = 0.3, H = 0.41;
      if (component == 0)
        return 4.0 * Um * p[1] * (H - p[1]) / (H * H);
      return 0.0;
    }
  };

  // Triangulation.
  Triangulation<dim> mesh;

  // Velocity finite element space.
  std::unique_ptr<FiniteElement<dim>> fe_vel;

  // Pressure finite element space.
  std::unique_ptr<FiniteElement<dim>> fe_pres;

  // Total finite element space.
  std::unique_ptr<FiniteElement<dim>> fe;

  // Quadrature formula.
  std::unique_ptr<Quadrature<dim>> quadrature;

  // Quadrature formula for boundary integrals.
  std::unique_ptr<Quadrature<dim - 1>> quadrature_boundary;

  // DoF handler.
  DoFHandler<dim> dof_handler;

  // DoF per block.
  std::vector<types::global_dof_index> dofs_per_block;

  // Sparsity pattern.
  BlockSparsityPattern sparsity_pattern;

  // Stiffness matrix.
  BlockSparseMatrix<double> stiffness_matrix;

  // Mass matrix.
  BlockSparseMatrix<double> mass_matrix;

  // Transport matrix.
  BlockSparseMatrix<double> transport_matrix;

  // System matrix.
  BlockSparseMatrix<double> system_matrix;

  // System right-hand side.
  BlockVector<double> system_rhs;

  // System solution.
  BlockVector<double> solution;
};

#endif