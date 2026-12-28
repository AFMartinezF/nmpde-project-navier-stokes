#ifndef PRECONDITIONERS_HPP
#define PRECONDITIONERS_HPP

#include <deal.II/base/index_set.h>

#include <deal.II/lac/precondition.h>
#include <deal.II/lac/solver_control.h>
#include <deal.II/lac/trilinos_parallel_block_vector.h>
#include <deal.II/lac/trilinos_precondition.h>
#include <deal.II/lac/trilinos_solver.h>
#include <deal.II/lac/trilinos_sparse_matrix.h>
#include <deal.II/lac/trilinos_vector.h>

#include <Teuchos_ParameterList.hpp>
#include <ml_MultiLevelPreconditioner.h>

#include <chrono>
#include <map>
#include <memory>
#include <string_view>

// Seconds spent in each small part of the solver, TimerOutput is too slow to measure them
inline std::map<std::string_view, double> part_seconds;

// Add to a part the time since the previous call of this function
inline void add_time_to(const std::string_view part){
  static std::chrono::steady_clock::time_point last = std::chrono::steady_clock::now();
  const std::chrono::steady_clock::time_point now = std::chrono::steady_clock::now();
  part_seconds[part] += std::chrono::duration<double>(now - last).count();
  last = now;
}

// The system matrix has the blocks [F, Bt; B, 0], each preconditioner approximates its inverse
// S is computed only in the first time step and reused in the next ones, its changes are very small
// Warning, if dt, theta, the viscosity or the mesh change during a run, S must be computed again
namespace Preconditioners {
  // Available preconditioners
  enum class Type { Identity, SIMPLE, aSIMPLE, aYosida };

  // Direct LU solver of the Trilinos library, the matrix must exist as long as this object
  class DirectSolver {
  public:
    // Factorize the matrix
    void initialize(const dealii::TrilinosWrappers::SparseMatrix &A){
      solver = std::make_unique<dealii::TrilinosWrappers::SolverDirect>(control);
      solver->initialize(A);
    }

    // Compute dst = A^{-1} src
    void vmult(dealii::TrilinosWrappers::MPI::Vector &dst,
               const dealii::TrilinosWrappers::MPI::Vector &src) const {
      solver->solve(dst, src);
    }

  private:
    // Required by the Trilinos class, a direct solver has no tolerance to control
    dealii::SolverControl control;
    std::unique_ptr<dealii::TrilinosWrappers::SolverDirect> solver;
  };

  // Algebraic multigrid (AMG) of the Trilinos library, an approximate solver that runs in parallel
  // It corrects the solution with smaller versions of the matrix, called levels
  // The matrix must exist as long as this object
  class MultigridSolver {
  public:
    // Build the levels of the matrix
    void initialize(const dealii::TrilinosWrappers::SparseMatrix &A){
      // Default options for symmetric positive definite matrices, S is one of them
      Teuchos::ParameterList params;
      ML_Epetra::SetDefaults("SA", params);

      // Smooth the error on each level, before and after going to the smaller one
      params.set("smoother: type", "symmetric Gauss-Seidel");
      params.set("smoother: pre or post", "both");

      // Direct LU factorization on the smallest level
      params.set("coarse: type", "Amesos-KLU");

      // Do not print the details of the levels
      params.set("ML output", 0);

      amg.initialize(A, params);
    }

    // Compute dst, an approximation of A^{-1} src
    void vmult(dealii::TrilinosWrappers::MPI::Vector &dst,
               const dealii::TrilinosWrappers::MPI::Vector &src) const {
      amg.vmult(dst, src);
    }

  private:
    dealii::TrilinosWrappers::PreconditionAMG amg;
  };

  // Inverse of the diagonal of F, each process computes the rows that it owns
  inline void inverse_diagonal(dealii::TrilinosWrappers::MPI::Vector &Dinv,
                               const dealii::TrilinosWrappers::SparseMatrix &F){
    const dealii::IndexSet owned = F.locally_owned_range_indices();
    Dinv.reinit(owned, F.get_mpi_communicator());
    for (const dealii::types::global_dof_index i : owned) Dinv[i] = 1.0 / F.diag_element(i);
    Dinv.compress(dealii::VectorOperation::insert);
  }

  // Create a vector with one entry for each row of A, distributed in the same way
  inline void reinit_like_rows(dealii::TrilinosWrappers::MPI::Vector &v,
                               const dealii::TrilinosWrappers::SparseMatrix &A){
    v.reinit(A.locally_owned_range_indices(), A.get_mpi_communicator());
  }

  // Approximate SIMPLE, ILU for F and algebraic multigrid for the Schur complement S
  class ApproxSimplePreconditioner {
  public:
    void initialize(const dealii::TrilinosWrappers::SparseMatrix &F_,
                    const dealii::TrilinosWrappers::SparseMatrix &Bt_,
                    const dealii::TrilinosWrappers::SparseMatrix &B_){
      Bt = &Bt_;
      B  = &B_;

      // ILU(0) approximation of F^{-1}, each process uses only its own rows and columns
      prec_F.initialize(F_);

      // S = B D^{-1} B^T, only the first time
      if (Dinv.size() == 0){
        inverse_diagonal(Dinv, F_);
        B_.mmult(S, Bt_, Dinv);
        prec_S.initialize(S);

        reinit_like_rows(tmp_u, F_);
        reinit_like_rows(tmp_p, B_);
      }
    }

    void vmult(dealii::TrilinosWrappers::MPI::BlockVector &dst,
               const dealii::TrilinosWrappers::MPI::BlockVector &src) const {
      add_time_to("orthogonalization");

      // 1. u* = F^{-1} r_u
      prec_F.vmult(dst.block(0), src.block(0));
      add_time_to("ILU solves");

      // 2. dp = S^{-1} (B u* - r_p)
      B->vmult(tmp_p, dst.block(0));
      tmp_p -= src.block(1);
      add_time_to("B and Bt products");
      prec_S.vmult(dst.block(1), tmp_p);
      add_time_to("AMG solves");

      // 3. u = u* - D^{-1} B^T dp
      Bt->vmult(tmp_u, dst.block(1));
      tmp_u.scale(Dinv);
      dst.block(0) -= tmp_u;
      add_time_to("B and Bt products");
    }

  private:
    const dealii::TrilinosWrappers::SparseMatrix *Bt = nullptr;
    const dealii::TrilinosWrappers::SparseMatrix *B  = nullptr;

    dealii::TrilinosWrappers::PreconditionILU prec_F;
    dealii::TrilinosWrappers::MPI::Vector Dinv;
    dealii::TrilinosWrappers::SparseMatrix S;
    MultigridSolver prec_S;

    mutable dealii::TrilinosWrappers::MPI::Vector tmp_u, tmp_p;
  };

  // Approximate SIMPLE, two-level Schwarz for F and AMG for the Schur complement S
  // Not used in the serial version, it needs the Trilinos matrices and MPI of the parallel version,
  // so it is not in the list of available preconditioners
  class ApproxSimplePreconditionerSchwarz {
  public:
    void initialize(const dealii::TrilinosWrappers::SparseMatrix &F_,
                    const dealii::TrilinosWrappers::SparseMatrix &Bt_,
                    const dealii::TrilinosWrappers::SparseMatrix &B_){
      Bt = &Bt_;
      B  = &B_;

      // Two-level Schwarz preconditioner for F
      Teuchos::ParameterList params_F;
      ML_Epetra::SetDefaults("DD", params_F);
      params_F.set("max levels", 2);

      // Additive Schwarz with local LU factorization
      params_F.set("smoother: type", "IFPACK");
      params_F.set("smoother: ifpack type", "Amesos");
      params_F.set("smoother: ifpack overlap", 0);

      // Only pre-smoothing
      params_F.set("smoother: pre or post", "pre");
      params_F.set("smoother: sweeps", 1);

      // Coarse grid correction
      params_F.set("coarse: type", "Gauss-Seidel");
      params_F.set("coarse: sweeps", 1);

      prec_F.initialize(F_, params_F);

      // Inverse of the diagonal of F
      const dealii::IndexSet owned_u = F_.locally_owned_range_indices();
      Dinv.reinit(owned_u, F_.get_mpi_communicator());
      for (const dealii::types::global_dof_index i : owned_u) Dinv[i] = 1.0 / F_.diag_element(i);
      Dinv.compress(dealii::VectorOperation::insert);

      // S = B D^{-1} B^T
      B_.mmult(S, Bt_, Dinv);

      // Multigrid preconditioner for the Schur complement
      Teuchos::ParameterList params_S;
      ML_Epetra::SetDefaults("SA", params_S);

      // Symmetric Gauss-Seidel, pre-smoothing only
      params_S.set("smoother: type", "symmetric Gauss-Seidel");
      params_S.set("smoother: pre or post", "pre");

      // Direct LU factorization on the coarse grid
      params_S.set("coarse: type", "Amesos-KLU");

      prec_S.initialize(S, params_S);

      tmp_u.reinit(owned_u, F_.get_mpi_communicator());
      tmp_p.reinit(B_.locally_owned_range_indices(), B_.get_mpi_communicator());
    }

    void vmult(dealii::TrilinosWrappers::MPI::BlockVector &dst,
               const dealii::TrilinosWrappers::MPI::BlockVector &src) const {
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

    dealii::TrilinosWrappers::PreconditionAMG prec_F;
    dealii::TrilinosWrappers::MPI::Vector Dinv;
    dealii::TrilinosWrappers::SparseMatrix S;
    dealii::TrilinosWrappers::PreconditionAMG prec_S;

    mutable dealii::TrilinosWrappers::MPI::Vector tmp_u, tmp_p;
  };

  // SIMPLE, direct LU factorization for both F and the Schur complement S
  class SimplePreconditioner {
  public:
    void initialize(const dealii::TrilinosWrappers::SparseMatrix &F_,
                    const dealii::TrilinosWrappers::SparseMatrix &Bt_,
                    const dealii::TrilinosWrappers::SparseMatrix &B_){
      Bt = &Bt_;
      B  = &B_;

      // Direct LU factorization of F
      prec_F.initialize(F_);

      // S = B D^{-1} B^T, only the first time
      if (Dinv.size() == 0){
        inverse_diagonal(Dinv, F_);
        B_.mmult(S, Bt_, Dinv);
        prec_S.initialize(S);

        reinit_like_rows(tmp_u, F_);
        reinit_like_rows(tmp_p, B_);
      }
    }

    void vmult(dealii::TrilinosWrappers::MPI::BlockVector &dst,
               const dealii::TrilinosWrappers::MPI::BlockVector &src) const {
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

    DirectSolver prec_F;
    dealii::TrilinosWrappers::MPI::Vector Dinv;
    dealii::TrilinosWrappers::SparseMatrix S;
    DirectSolver prec_S;

    mutable dealii::TrilinosWrappers::MPI::Vector tmp_u, tmp_p;
  };

  // Approximate Yosida, uses the lumped mass matrix in the Schur complement S
  class ApproxYosidaPreconditioner {
  public:
    void initialize(const dealii::TrilinosWrappers::SparseMatrix &F_,
                    const dealii::TrilinosWrappers::SparseMatrix &Bt_,
                    const dealii::TrilinosWrappers::SparseMatrix &B_,
                    const dealii::TrilinosWrappers::MPI::Vector &yosida_weights){
      F  = &F_;
      Bt = &Bt_;
      B  = &B_;

      // ILU approximation of F^{-1}
      prec_F.initialize(F_);

      // S = dt * B * M_lumped^{-1} * B^T, only the first time
      if (tmp_u.size() == 0){
        B_.mmult(S, Bt_, yosida_weights);
        prec_S.initialize(S);

        reinit_like_rows(tmp_u, F_);
        reinit_like_rows(tmp_p, B_);
        reinit_like_rows(tmp_Bt_p, F_);
      }
    }

    void vmult(dealii::TrilinosWrappers::MPI::BlockVector &dst,
               const dealii::TrilinosWrappers::MPI::BlockVector &src) const {
      // 1. Predict the velocity, u* = F_hat^{-1} r_u
      prec_F.vmult(dst.block(0), src.block(0));

      // 2. Calculate the pressure correction, dp = S^{-1} (B u* - r_p)
      B->vmult(tmp_p, dst.block(0));
      tmp_p -= src.block(1);
      prec_S.vmult(dst.block(1), tmp_p);

      // 3. Correct the velocity, u = F_hat^{-1} (F u* - B^T dp)
      F->vmult(tmp_u, dst.block(0));
      Bt->vmult(tmp_Bt_p, dst.block(1));
      tmp_u -= tmp_Bt_p;
      prec_F.vmult(dst.block(0), tmp_u);
    }

  private:
    const dealii::TrilinosWrappers::SparseMatrix *F  = nullptr;
    const dealii::TrilinosWrappers::SparseMatrix *Bt = nullptr;
    const dealii::TrilinosWrappers::SparseMatrix *B  = nullptr;

    dealii::TrilinosWrappers::PreconditionILU prec_F;
    dealii::TrilinosWrappers::SparseMatrix S;
    DirectSolver prec_S;

    mutable dealii::TrilinosWrappers::MPI::Vector tmp_u;
    mutable dealii::TrilinosWrappers::MPI::Vector tmp_p;
    mutable dealii::TrilinosWrappers::MPI::Vector tmp_Bt_p;
  };
}

#endif
