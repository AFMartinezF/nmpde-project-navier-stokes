#ifndef PRECONDITIONERS_HPP
#define PRECONDITIONERS_HPP

#include <deal.II/base/index_set.h>

#include <deal.II/lac/precondition.h>
#include <deal.II/lac/trilinos_parallel_block_vector.h>
#include <deal.II/lac/trilinos_precondition.h>
#include <deal.II/lac/trilinos_sparse_matrix.h>
#include <deal.II/lac/trilinos_vector.h>

#include <Teuchos_ParameterList.hpp>
#include <ml_MultiLevelPreconditioner.h>
#include <deal.II/lac/trilinos_solver.h>
#include <deal.II/lac/solver_control.h>

// The system matrix has the blocks [F, Bt; B, 0], each preconditioner approximates its inverse
namespace Preconditioners {
  // Available preconditioners
  enum class Type { Identity, SIMPLE, aSIMPLE, aSIMPLE_Schwarz, aYosida };

  // Approximate SIMPLE, ILU for F and algebraic multigrid (AMG) for the Schur complement S
  class ApproxSimplePreconditioner {
  public:
    void initialize(const dealii::TrilinosWrappers::SparseMatrix &F_,
                    const dealii::TrilinosWrappers::SparseMatrix &Bt_,
                    const dealii::TrilinosWrappers::SparseMatrix &B_){
      Bt = &Bt_;
      B  = &B_;

      // ILU(0) approximation of F^{-1}
      prec_F.initialize(F_);

      // Inverse of the diagonal of F
      const dealii::IndexSet owned_u = F_.locally_owned_range_indices();
      Dinv.reinit(owned_u, F_.get_mpi_communicator());
      for (const dealii::types::global_dof_index i : owned_u) Dinv[i] = 1.0 / F_.diag_element(i);
      Dinv.compress(dealii::VectorOperation::insert);

      // S = B D^{-1} B^T
      B_.mmult(S, Bt_, Dinv);
      prec_S.initialize(S);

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

    dealii::TrilinosWrappers::PreconditionILU prec_F;
    dealii::TrilinosWrappers::MPI::Vector Dinv;
    dealii::TrilinosWrappers::SparseMatrix S;
    dealii::TrilinosWrappers::PreconditionAMG prec_S;

    mutable dealii::TrilinosWrappers::MPI::Vector tmp_u, tmp_p;
  };

  // Approximate SIMPLE, two-level Schwarz for F and AMG for the Schur complement S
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

      // Inverse of the diagonal of F
      const dealii::IndexSet owned_u = F_.locally_owned_range_indices();
      Dinv.reinit(owned_u, F_.get_mpi_communicator());
      for (const dealii::types::global_dof_index i : owned_u) Dinv[i] = 1.0 / F_.diag_element(i);
      Dinv.compress(dealii::VectorOperation::insert);

      // S = B D^{-1} B^T, also with a direct LU factorization
      B_.mmult(S, Bt_, Dinv);
      prec_S.initialize(S);

      tmp_u.reinit(owned_u, F_.get_mpi_communicator());
      tmp_p.reinit(B_.locally_owned_range_indices(), B_.get_mpi_communicator());
    }

    void vmult(dealii::TrilinosWrappers::MPI::BlockVector &dst,
               const dealii::TrilinosWrappers::MPI::BlockVector &src) const {
      // 1. u* = F^{-1} r_u
      prec_F.solve(dst.block(0), src.block(0));

      // 2. dp = S^{-1} (B u* - r_p)
      B->vmult(tmp_p, dst.block(0));
      tmp_p -= src.block(1);
      prec_S.solve(dst.block(1), tmp_p);

      // 3. u = u* - D^{-1} B^T dp
      Bt->vmult(tmp_u, dst.block(1));
      tmp_u.scale(Dinv);
      dst.block(0) -= tmp_u;
    }

  private:
    const dealii::TrilinosWrappers::SparseMatrix *Bt = nullptr;
    const dealii::TrilinosWrappers::SparseMatrix *B  = nullptr;

    dealii::TrilinosWrappers::MPI::Vector Dinv;
    dealii::TrilinosWrappers::SparseMatrix S;

    // Solver controls for the direct solvers
    dealii::SolverControl control_F;
    dealii::SolverControl control_S;

    // Direct LU solvers for velocity and pressure
    mutable dealii::TrilinosWrappers::SolverDirect prec_F{control_F};
    mutable dealii::TrilinosWrappers::SolverDirect prec_S{control_S};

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

      // S = dt * B * M_lumped^{-1} * B^T
      B_.mmult(S, Bt_, yosida_weights);

      // AMG approximation of S^{-1}
      prec_S.initialize(S);

      tmp_u.reinit(F_.locally_owned_range_indices(), F_.get_mpi_communicator());
      tmp_p.reinit(B_.locally_owned_range_indices(), B_.get_mpi_communicator());
      tmp_Bt_p.reinit(F_.locally_owned_range_indices(), F_.get_mpi_communicator());
    }

    void vmult(dealii::TrilinosWrappers::MPI::BlockVector &dst,
               const dealii::TrilinosWrappers::MPI::BlockVector &src) const {
      // 1. Predict the velocity, u* = F_hat^{-1} r_u
      prec_F.vmult(dst.block(0), src.block(0));

      // 2. Calculate the pressure correction, dp = S_hat^{-1} (B u* - r_p)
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
    dealii::TrilinosWrappers::PreconditionAMG prec_S;

    mutable dealii::TrilinosWrappers::MPI::Vector tmp_u;
    mutable dealii::TrilinosWrappers::MPI::Vector tmp_p;
    mutable dealii::TrilinosWrappers::MPI::Vector tmp_Bt_p;
  };
}

#endif
