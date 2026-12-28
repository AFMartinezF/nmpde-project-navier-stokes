#ifndef NAVIER_STOKES_HPP
#define NAVIER_STOKES_HPP

#include "Preconditioners.hpp"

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

#include <deal.II/grid/grid_in.h>
#include <deal.II/grid/grid_tools.h>
#include <deal.II/grid/tria.h>
#include <deal.II/grid/tria_description.h>

#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/block_sparsity_pattern.h>
#include <deal.II/lac/solver_gmres.h>
#include <deal.II/lac/trilinos_block_sparse_matrix.h>
#include <deal.II/lac/trilinos_parallel_block_vector.h>

#include <deal.II/numerics/data_out.h>
#include <deal.II/numerics/matrix_tools.h>
#include <deal.II/numerics/vector_tools.h>

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>

// Class managing the differential problem
template <int dim>
class NavierStokes {
public:
  // Geometry parameters
  static constexpr dealii::types::boundary_id cylinder_id = 5;
  static constexpr double D = 0.1;  // Cylinder diameter
  static constexpr double H = 0.41; // Channel height

  // Inlet velocity parameters
  static constexpr double Um = (dim == 2) ? 1.5 : 2.25;
  static constexpr double U_ref = (dim == 2) ? ((2.0 / 3.0) * Um) : ((4.0 / 9.0) * Um);

  // Reference Reynolds number (constant viscosity)
  double reference_reynolds() const { return U_ref * D / nu(dealii::Point<dim>()); }

  // Constructor
  NavierStokes(const std::string &mesh_file_name_,
               const bool &steady_,
               const unsigned int &r_,
               const double &T_,
               const double &dt_,
               const double &theta_,
               const std::function<double(const dealii::Point<dim> &)> &nu_,
               const std::function<dealii::Tensor<1, dim>(const dealii::Point<dim> &)> &f_,
               const dealii::Function<dim> &u0_,
               const Preconditioners::Type preconditioner_type_,
               const std::string &output_dir_ = ".")
    : mesh_file_name(mesh_file_name_)
    , steady(steady_)
    , r(r_)
    , T(T_)
    , dt(dt_)
    , theta(theta_)
    , nu(nu_)
    , f(f_)
    , u0(u0_)
    , preconditioner_type(preconditioner_type_)
    , output_dir(output_dir_)
  {}

  // Read the mesh and initialize the finite elements, matrices and vectors
  void setup();

  // Assemble the part of the system that does not change in time
  void assemble();

  // Assemble the part of the system that changes at each time step
  void assemble_time_step(const unsigned int time_step);

  // Assemble and solve the system of one time step
  void solve_time_step(const unsigned int time_step);

  // Build the selected preconditioner and solve the linear system with it
  void select_preconditioner_and_solve(
    dealii::SolverGMRES<dealii::TrilinosWrappers::MPI::BlockVector> &solver);

  // Advance in time from 0 to T
  void solve();

  // Write the solution to a file that can be opened with ParaView
  void output(const unsigned int &time_step) const;

  // Compute the forces on the cylinder boundary
  dealii::Tensor<1, dim> compute_forces(const dealii::types::boundary_id cylinder_id) const;

  // Compute the force coefficients and write them to a CSV file
  void output_forces(const unsigned int time_step) const;

protected:
  // Prints only on process 0, so each message appears once
  dealii::ConditionalOStream pcout{
    std::cout, dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0};

  // Measures the wall time of each section, prints a summary table when the program ends
  // The time of a section is the one of the slowest process
  mutable dealii::TimerOutput timer{MPI_COMM_WORLD, pcout, dealii::TimerOutput::summary,
                                    dealii::TimerOutput::wall_times};

  // Name of the mesh
  const std::string mesh_file_name;

  // Steady boolean
  const bool steady;

  // Pressure degree, the velocity degree is r + 1 (Taylor-Hood elements)
  const unsigned int r;

  // Time step quantities
  const double T, dt, theta;
  double time = 0.0;

  // Viscosity coefficient
  std::function<double(const dealii::Point<dim> &)> nu;

  // Forcing term
  std::function<dealii::Tensor<1, dim>(const dealii::Point<dim> &)> f;

  // Initial condition
  const dealii::Function<dim> &u0;

  // Selected preconditioner
  const Preconditioners::Type preconditioner_type;

  // Directory where the vtu, pvd and forces.csv files are written, it is created if missing
  const std::string output_dir;

  // Inflow boundary function
  class InletVelocity : public dealii::Function<dim> {
  public:
    InletVelocity(const double t_, const bool steady_) : dealii::Function<dim>(dim + 1), t(t_), steady(steady_) {}

    double value(const dealii::Point<dim> &p, const unsigned int component) const override {
      if (component != 0) return 0.0;

      const double factor = (steady) ? 1.0 : std::sin(M_PI * t / 8.0);

      if constexpr (dim == 2)
        return 4.0 * Um * p[1] * (H - p[1]) * factor / (H * H);
      else
        return 16.0 * Um * p[1] * (H - p[1]) * p[2] * (H - p[2]) * factor /
               (H * H * H * H);
    }

  private:
    const double t;
    const bool steady;
  };

  // Call GMRES with a preconditioner that is already initialized
  template <typename PreconditionerType>
  void solve_with(dealii::SolverGMRES<dealii::TrilinosWrappers::MPI::BlockVector> &solver,
                  const PreconditionerType &preconditioner);

  // Mesh, each process stores only its cells and the ghost cells around them
  dealii::parallel::fullydistributed::Triangulation<dim> mesh{MPI_COMM_WORLD};

  // Velocity finite element space
  std::unique_ptr<dealii::FiniteElement<dim>> fe_vel;

  // Pressure finite element space
  std::unique_ptr<dealii::FiniteElement<dim>> fe_pres;

  // Total finite element space
  std::unique_ptr<dealii::FiniteElement<dim>> fe;

  // Quadrature formula
  std::unique_ptr<dealii::Quadrature<dim>> quadrature;

  // Quadrature formula for boundary integrals
  std::unique_ptr<dealii::Quadrature<dim - 1>> quadrature_boundary;

  // DoF handler
  dealii::DoFHandler<dim> dof_handler;

  // Number of velocity DoFs and number of pressure DoFs
  std::vector<dealii::types::global_dof_index> dofs_per_block;

  // DoFs owned by this process, for each block
  std::vector<dealii::IndexSet> block_owned_dofs;

  // DoFs that this process needs to read, the owned ones and the ones of its neighbours (ghosts)
  std::vector<dealii::IndexSet> block_relevant_dofs;

  // Sparsity pattern
  dealii::TrilinosWrappers::BlockSparsityPattern sparsity_pattern;

  // Time independent part of the system matrix (mass and stiffness terms)
  dealii::TrilinosWrappers::BlockSparseMatrix const_system_matrix;

  // Time independent part of the right-hand side (forcing term)
  dealii::TrilinosWrappers::MPI::BlockVector const_system_rhs;

  // Transport matrix
  dealii::TrilinosWrappers::BlockSparseMatrix transport_matrix;

  // System matrix
  dealii::TrilinosWrappers::BlockSparseMatrix system_matrix;

  // System right-hand side
  dealii::TrilinosWrappers::MPI::BlockVector system_rhs;

  // System solution, only the DoFs owned by this process, GMRES writes here
  dealii::TrilinosWrappers::MPI::BlockVector solution_owned;

  // Solutions of the two previous time steps, only the owned DoFs
  dealii::TrilinosWrappers::MPI::BlockVector solution_old;
  dealii::TrilinosWrappers::MPI::BlockVector solution_two_old;

  // Copy of the solution with the ghost DoFs, used to read its values in the cells
  dealii::TrilinosWrappers::MPI::BlockVector solution;

  // Extrapolated solution 2 u^n - u^(n-1) with the ghost DoFs, it linearizes the transport term
  dealii::TrilinosWrappers::MPI::BlockVector extrapolated_solution;

  // Scaled inverse lumped velocity mass matrix for aYosida
  dealii::TrilinosWrappers::MPI::Vector yosida_weights;

  // Preconditioners, stored here to reuse their Schur complement in all the time steps
  Preconditioners::SimplePreconditioner simple;
  Preconditioners::ApproxSimplePreconditioner approx_simple;
  Preconditioners::ApproxYosidaPreconditioner approx_yosida;

  // Time and file name of each output, used to write the pvd file
  mutable std::vector<std::pair<double, std::string>> times_and_names;
};

#endif
