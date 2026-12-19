#ifndef NAVIER_STOKES_HPP
#define NAVIER_STOKES_HPP

#include <deal.II/base/conditional_ostream.h>
#include <deal.II/base/index_set.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/base/table.h>
#include <deal.II/base/timer.h>

#include <deal.II/distributed/fully_distributed_tria.h>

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
#include <deal.II/grid/grid_tools.h>
#include <deal.II/grid/tria.h>
#include <deal.II/grid/tria_description.h>

#include <deal.II/lac/block_sparsity_pattern.h>
#include <deal.II/lac/solver_cg.h>
#include <deal.II/lac/solver_gmres.h>
#include <deal.II/lac/trilinos_block_sparse_matrix.h>
#include <deal.II/lac/trilinos_parallel_block_vector.h>
#include <deal.II/lac/trilinos_precondition.h>
#include <deal.II/lac/trilinos_sparse_matrix.h>
#include <deal.II/lac/trilinos_vector.h>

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

  // Geometry parameters
  static constexpr types::boundary_id cylinder_id = 5;
  static constexpr double D = 0.1;  // Cylinder diameter
  static constexpr double H = 0.41; // Channel height

  // Inlet velocity parameters
  static constexpr double Um    = 1.5; // Maximum inlet velocity
  static constexpr double U_ref = (2.0 / 3.0) * Um;

  // Reference Reynolds number (constant viscosity)
  double reference_reynolds() const { return U_ref * D / nu(Point<dim>()); }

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
    void initialize(const dealii::TrilinosWrappers::SparseMatrix &F_,
                    const dealii::TrilinosWrappers::SparseMatrix &Bt_,   // block(0,1)
                    const dealii::TrilinosWrappers::SparseMatrix &B_)    // block(1,0)
    {
      Bt = &Bt_;
      B  = &B_;

      prec_F.initialize(F_);                 // ILU(0) for F^{-1}

      const dealii::IndexSet owned_u = F_.locally_owned_range_indices();
      Dinv.reinit(owned_u, F_.get_mpi_communicator());
      for (const dealii::types::global_dof_index i : owned_u)
        Dinv[i] = 1.0 / F_.diag_element(i);
      Dinv.compress(dealii::VectorOperation::insert);

      // S = B D^{-1} B^T
      B_.mmult(S, Bt_, Dinv);
      prec_S.initialize(S);

      tmp_u.reinit(owned_u, F_.get_mpi_communicator());
      tmp_p.reinit(B_.locally_owned_range_indices(), B_.get_mpi_communicator());
    }

    void vmult(dealii::TrilinosWrappers::MPI::BlockVector &dst,
               const dealii::TrilinosWrappers::MPI::BlockVector &src) const
    {
      // 1. u* = F^{-1} r_u
      prec_F.vmult(dst.block(0), src.block(0));

      // 2. dp = S^{-1} (B u* - r_p)
      B->vmult(tmp_p, dst.block(0));
      tmp_p -= src.block(1);
      prec_S.vmult(dst.block(1), tmp_p);

      // 3. u = u* - D^{-1} B^T dp
      Bt->vmult(tmp_u, dst.block(1));
      tmp_u.scale(Dinv);
      dst.block(0) -= tmp_u;
    }
  
  private:
    const dealii::TrilinosWrappers::SparseMatrix *Bt = nullptr;
    const dealii::TrilinosWrappers::SparseMatrix *B  = nullptr;

    dealii::TrilinosWrappers::PreconditionILU prec_F;
    dealii::TrilinosWrappers::MPI::Vector     Dinv;
    dealii::TrilinosWrappers::SparseMatrix    S;
    dealii::TrilinosWrappers::PreconditionAMG prec_S;

    mutable dealii::TrilinosWrappers::MPI::Vector tmp_u, tmp_p;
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

  // Compute the forces on the cylinder boundary
  Tensor<1, dim> compute_forces(const types::boundary_id cylinder_id) const;

  // Compute the force coefficients and write them to a CSV file
  void output_forces(const unsigned int time_step) const;

  // Compute the error against a given exact solution.
  double
  compute_error(const VectorTools::NormType &norm_type,
                const Function<dim>         &exact_solution) const;

protected:
  dealii::ConditionalOStream pcout{
    std::cout, dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0};

  // Measures the wall time of each section, prints a summary table when the program ends
  mutable dealii::TimerOutput timer{MPI_COMM_WORLD, pcout, dealii::TimerOutput::summary,
                                    dealii::TimerOutput::wall_times};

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
  dealii::parallel::fullydistributed::Triangulation<dim> mesh{MPI_COMM_WORLD};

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

  std::vector<dealii::IndexSet> block_owned_dofs;
  std::vector<dealii::IndexSet> block_relevant_dofs;

  // Sparsity pattern.
  dealii::TrilinosWrappers::BlockSparsityPattern sparsity_pattern;

  // Time independent part of the system matrix (mass and stiffness terms).
  dealii::TrilinosWrappers::BlockSparseMatrix const_system_matrix;

  // Time independent part of the right-hand side (forcing term).
  dealii::TrilinosWrappers::MPI::BlockVector const_system_rhs;

  // Transport matrix.
  dealii::TrilinosWrappers::BlockSparseMatrix transport_matrix;

  // System matrix.
  dealii::TrilinosWrappers::BlockSparseMatrix system_matrix;

  // System right-hand side.
  dealii::TrilinosWrappers::MPI::BlockVector system_rhs;

  // System solution.
  dealii::TrilinosWrappers::MPI::BlockVector solution;
  
  // Previous solutions.
  dealii::TrilinosWrappers::MPI::BlockVector solution_old;
  dealii::TrilinosWrappers::MPI::BlockVector solution_two_old;

  // pvd recorder
  mutable std::vector<std::pair<double, std::string>> times_and_names;
};

#endif