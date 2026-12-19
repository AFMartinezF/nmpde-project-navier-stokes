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
#include <deal.II/lac/sparse_direct.h>
#include <deal.II/lac/sparse_ilu.h>

#include <deal.II/numerics/data_out.h>
#include <deal.II/numerics/matrix_tools.h>
#include <deal.II/numerics/vector_tools.h>

#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <iomanip>
#include <map>
#include <cmath>

/* ==================== DONE THUS FAR ==================== */

using namespace dealii;

/**
 * Class managing the differential problem.
 */
class NavierStokes
{
public:
  // Physical dimension (2D, 3D)
  static constexpr unsigned int dim = 2;

  // Geometry parameters.
  static constexpr types::boundary_id cylinder_id = 5;
  static constexpr double D = 0.1;  // Cylinder diameter.
  static constexpr double H = 0.41; // Channel height.

  // Inlet velocity parameters.
  static constexpr double Um = 1.5; // Maximum inlet velocity. 
  static constexpr double U_ref = (2.0 / 3.0) * Um;

  // Reference Reynolds number (constant viscosity).
  double reference_reynolds() const
  {
    return U_ref * D / nu(Point<dim>());
  }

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


  // Vibe coded slop preconditioner, hope it works
  class SimplePreconditioner
  {
  public:
    void initialize(const SparseMatrix<double> &F_,
                    const SparseMatrix<double> &Bt_,   // block(0,1)
                    const SparseMatrix<double> &B_)    // block(1,0)
    {
      Bt = &Bt_;
      B  = &B_;

      prec_F.initialize(F_);                 // ILU(0) for F^{-1}

      Dinv.reinit(F_.m());
      for (unsigned int i = 0; i < F_.m(); ++i)
        Dinv[i] = 1.0 / F_.diag_element(i);

      // S_hat = -B D^{-1} B^T
      S_pattern.reinit(B_.m(), B_.m(), 1);   // placeholder, rebuilt by mmult
      S_pattern.compress();
      S.reinit(S_pattern);
      B_.mmult(S, Bt_, Dinv);
      S *= -1.0;
      S_direct.initialize(S);                // small pressure system: exact solve

      tmp_u.reinit(F_.m());
      tmp_p.reinit(B_.m());
    }

    void vmult(BlockVector<double> &dst, const BlockVector<double> &src) const
    {
      // 1. u* = F^{-1} r_u
      prec_F.vmult(dst.block(0), src.block(0));

      // 2. dp = S_hat^{-1} (r_p - B u*)
      B->vmult(tmp_p, dst.block(0));
      tmp_p.sadd(-1.0, src.block(1));
      S_direct.vmult(dst.block(1), tmp_p);

      // 3. u = u* - D^{-1} B^T dp
      Bt->vmult(tmp_u, dst.block(1));
      for (unsigned int i = 0; i < tmp_u.size(); ++i)
        dst.block(0)[i] -= Dinv[i] * tmp_u[i];
      }
  
  private:
    const SparseMatrix<double> *Bt = nullptr;
    const SparseMatrix<double> *B  = nullptr;
  
    SparseILU<double>    prec_F;
    Vector<double>       Dinv;
    SparsityPattern      S_pattern;
    SparseMatrix<double> S;
    SparseDirectUMFPACK  S_direct;
  
    mutable Vector<double> tmp_u, tmp_p;
  };

  // Initialization.
  void
  setup();

  // System assembly.
  void
  assemble();

  // Time-dependent system assembly.
  void
  assemble_time_step(const unsigned int time_step);

  // Time step solver.
  void
  solve_time_step(const unsigned int time_step);

  // System solution.
  void
  solve();

  // Output.
  void
  output(const unsigned int &time_step) const;

  // Add function to compute forces on the cylinder boundary
  Tensor<1, dim> compute_forces(const types::boundary_id cylinder_id) const;

  // Calculate force coefficients and write results to CSV.
  void output_forces(const unsigned int time_step) const;

  // Compute the error against a given exact solution.
  double

protected:
  // Name of the mesh.
  const std::string mesh_file_name;

  // Pressure degree. (Taylor Hoods)
  const unsigned int r;

  // Time step quantities.
  const double T, dt, theta;
  double time = 0.0;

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
    InletVelocity(const double t_) : Function<dim>(dim + 1), t(t_) {}

    double value(const Point<dim> &p, const unsigned int component) const override
    {
      if (component == 0)
        return 4.0 * Um * p[1] * (H - p[1]) * sin(M_PI * t / 8) / (H * H);
      return 0.0;
    }
  private:
  const double t;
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
  BlockSparseMatrix<double> const_system_matrix;

  // Constant right-hand side.
  BlockVector<double> const_system_rhs;

  // Transport matrix.
  BlockSparseMatrix<double> transport_matrix;

  // System matrix.
  BlockSparseMatrix<double> system_matrix;

  // System right-hand side.
  BlockVector<double> system_rhs;

  // System solution.
  BlockVector<double> solution;
  
  // Previous solutions.
  BlockVector<double> solution_old;
  BlockVector<double> solution_two_old;

  // Transport interpolated term.
  BlockVector<double> interpolated_transport;

  // pvd recorder
  mutable std::vector<std::pair<double, std::string>> times_and_names;

};

#endif