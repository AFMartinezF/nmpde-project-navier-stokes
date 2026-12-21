#pragma once
#include <deal.II/base/index_set.h>
#include <deal.II/base/mpi.h>

#include <deal.II/lac/precondition.h>
#include <deal.II/lac/trilinos_parallel_block_vector.h>
#include <deal.II/lac/trilinos_precondition.h>
#include <deal.II/lac/trilinos_sparse_matrix.h>
#include <deal.II/lac/trilinos_vector.h>
#include <Teuchos_ParameterList.hpp>
#include <ml_MultiLevelPreconditioner.h>
#include <deal.II/lac/trilinos_solver.h>
#include <deal.II/lac/solver_control.h>

namespace Preconditioners
{
  using namespace dealii;

  // Available preconditioners.
  enum class Type
  {
    Identity,
    SIMPLE,
    aSIMPLE,
    aSIMPLE_Schwarz,
    Yosida,
    aYosida
  };


  class ApproxSimplePreconditioner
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

  class ApproxSimplePreconditionerSchwarz
  {
  public:
    void initialize(const dealii::TrilinosWrappers::SparseMatrix &F_,
                    const dealii::TrilinosWrappers::SparseMatrix &Bt_,   // block(0,1)
                    const dealii::TrilinosWrappers::SparseMatrix &B_)    // block(1,0)
    {
      Bt = &Bt_;
      B  = &B_;

      // Two-level Schwarz preconditioner for F.
      Teuchos::ParameterList params_F;
          
      ML_Epetra::SetDefaults("DD", params_F);
          
      // Two-level hierarchy.
      params_F.set("max levels", 2);
          
      // Additive Schwarz with local LU factorization.
      params_F.set("smoother: type", "IFPACK");
      params_F.set("smoother: ifpack type", "Amesos");
      params_F.set("smoother: ifpack overlap", 0);
          
      // Only pre-smoothing.
      params_F.set("smoother: pre or post", "pre");
      params_F.set("smoother: sweeps", 1);
          
      // Coarse grid correction.
      params_F.set("coarse: type", "Gauss-Seidel");
      params_F.set("coarse: sweeps", 1);
          
      prec_F.initialize(F_, params_F);

      const dealii::IndexSet owned_u = F_.locally_owned_range_indices();
      Dinv.reinit(owned_u, F_.get_mpi_communicator());
      for (const dealii::types::global_dof_index i : owned_u)
        Dinv[i] = 1.0 / F_.diag_element(i);
      Dinv.compress(dealii::VectorOperation::insert);

      // S = B D^{-1} B^T
      B_.mmult(S, Bt_, Dinv);
      
      // Multigrid preconditioner for the Schur complement.
      Teuchos::ParameterList params_S;
          
      ML_Epetra::SetDefaults("SA", params_S);
          
      // Symmetric Gauss-Seidel pre-smoothing only.
      params_S.set("smoother: type", "symmetric Gauss-Seidel");
      params_S.set("smoother: pre or post", "pre");
          
      // Direct LU factorization on the coarse grid.
      params_S.set("coarse: type", "Amesos-KLU");
          
      prec_S.initialize(S, params_S);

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

    dealii::TrilinosWrappers::PreconditionAMG prec_F;
    dealii::TrilinosWrappers::MPI::Vector     Dinv;
    dealii::TrilinosWrappers::SparseMatrix    S;
    dealii::TrilinosWrappers::PreconditionAMG prec_S;

    mutable dealii::TrilinosWrappers::MPI::Vector tmp_u, tmp_p;
  };

  class SimplePreconditioner
  {
  public:
    void initialize(const dealii::TrilinosWrappers::SparseMatrix &F_,
                    const dealii::TrilinosWrappers::SparseMatrix &Bt_,   // block(0,1)
                    const dealii::TrilinosWrappers::SparseMatrix &B_)    // block(1,0)
    {
      Bt = &Bt_;
      B  = &B_;

      prec_F.initialize(F_);  // Direct LU factorization of F.

      const dealii::IndexSet owned_u = F_.locally_owned_range_indices();
      Dinv.reinit(owned_u, F_.get_mpi_communicator());
      for (const dealii::types::global_dof_index i : owned_u)
        Dinv[i] = 1.0 / F_.diag_element(i);
      Dinv.compress(dealii::VectorOperation::insert);

      // S = B D^{-1} B^T
      B_.mmult(S, Bt_, Dinv);
      prec_S.initialize(S); // Direct LU factorization of S.

      tmp_u.reinit(owned_u, F_.get_mpi_communicator());
      tmp_p.reinit(B_.locally_owned_range_indices(), B_.get_mpi_communicator());
    }

    void vmult(dealii::TrilinosWrappers::MPI::BlockVector &dst,
               const dealii::TrilinosWrappers::MPI::BlockVector &src) const
    {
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

    dealii::TrilinosWrappers::MPI::Vector     Dinv;
    dealii::TrilinosWrappers::SparseMatrix    S;
    // Solver controls for the direct solvers.
    dealii::SolverControl control_F;
    dealii::SolverControl control_S;

    // Direct LU solvers for velocity and pressure.
    mutable dealii::TrilinosWrappers::SolverDirect prec_F{control_F};
    mutable dealii::TrilinosWrappers::SolverDirect prec_S{control_S};

    mutable dealii::TrilinosWrappers::MPI::Vector tmp_u, tmp_p;
  };

  /**
  // Approximate SIMPLE preconditioner
  class ApproxSimplePreconditioner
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
      // 1. u* = F^{-1} r_u, Predict velocity using an ILU approximation of F^{-1}.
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

  // SIMPLE preconditioner
  // Difference from ApproxSimplePreconditioner: F^{-1} is computed using a direct LU factorization instead of an ILU approximation.
  class SimplePreconditioner
  {
  public:
    void initialize(const SparseMatrix<double> &F_,
                    const SparseMatrix<double> &Bt_,   // block(0,1)
                    const SparseMatrix<double> &B_)    // block(1,0)
    {
      Bt = &Bt_;
      B  = &B_;

      prec_F.initialize(F_); // Direct LU factorization of F.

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
      // 1. Predict velocity using a direct solve of F.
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
  
    SparseDirectUMFPACK prec_F;
    Vector<double>       Dinv;
    SparsityPattern      S_pattern;
    SparseMatrix<double> S;
    SparseDirectUMFPACK  S_direct;
  
    mutable Vector<double> tmp_u, tmp_p;
  };

  // Yosida preconditioner
  class YosidaPreconditioner
  {
  public:
    void initialize(const SparseMatrix<double> &F_,
                const SparseMatrix<double> &Bt_, // block(0,1)
                const SparseMatrix<double> &B_,  // block(1,0)
                const SparseMatrix<double> &M_,  // Velocity mass matrix
                const double dt)
    {
      Bt = &Bt_;
      B  = &B_;

      prec_F.initialize(F_); // Direct LU factorization of F.

      // Approximate F^{-1} using dt * diag(M)^{-1}.
      Dinv.reinit(M_.m());

      for (unsigned int i = 0; i < M_.m(); ++i)
        Dinv[i] = dt / M_.diag_element(i);

      // S_hat = -dt * B * diag(M)^{-1} * B^T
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
      // 1. Predict velocity using a direct solve of F.
      prec_F.vmult(dst.block(0), src.block(0));

      // 2. dp = S_hat^{-1} (r_p - B u*)
      B->vmult(tmp_p, dst.block(0));
      tmp_p.sadd(-1.0, src.block(1));
      S_direct.vmult(dst.block(1), tmp_p);

      // 3. Correct velocity using a second direct solve of F.
      // u = F^{-1} (r_u - B^T dp) 
      Bt->vmult(tmp_u, dst.block(1));
      tmp_u.sadd(-1.0, src.block(0));  
      prec_F.vmult(dst.block(0), tmp_u);
    }
  
  private:
    const SparseMatrix<double> *Bt = nullptr;
    const SparseMatrix<double> *B  = nullptr;
  
    SparseDirectUMFPACK prec_F;
    Vector<double>       Dinv;
    SparsityPattern      S_pattern;
    SparseMatrix<double> S;
    SparseDirectUMFPACK  S_direct;
  
    mutable Vector<double> tmp_u, tmp_p;
  };



  // Approximate Yosida preconditioner
  class ApproxYosidaPreconditioner
  {
  public:
    void initialize(const SparseMatrix<double> &F_,
                const SparseMatrix<double> &Bt_, // block(0,1)
                const SparseMatrix<double> &B_,  // block(1,0)
                const SparseMatrix<double> &M_,  // Velocity mass matrix
                const double dt)
    {
      F  = &F_;
      Bt = &Bt_;
      B  = &B_;

      prec_F.initialize(F_); // ILU(0) factorization of F.

      // Construct the inverse lumped mass matrix scaled by dt.
      Dinv.reinit(M_.m());  
      for (unsigned int i = 0; i < M_.m(); ++i)
      {
      double row_sum = 0.0;  
      for (auto entry = M_.begin(i); entry != M_.end(i); ++entry)
          row_sum += std::abs(entry->value());  
      AssertThrow(row_sum > 0.0,
                  ExcMessage("Zero lumped mass matrix entry."));  
      Dinv[i] = dt / row_sum;
      }

      // S_hat = -dt * B * diag(M)^{-1} * B^T
      S_pattern.reinit(B_.m(), B_.m(), 1);   // placeholder, rebuilt by mmult
      S_pattern.compress();
      S.reinit(S_pattern);
      B_.mmult(S, Bt_, Dinv);
      S *= -1.0;
      S_direct.initialize(S);                // small pressure system: exact solve

      tmp_u.reinit(F_.m());
      tmp_p.reinit(B_.m());
      tmp_Bt_p.reinit(F_.m());
    }

    void vmult(BlockVector<double> &dst,
           const BlockVector<double> &src) const
    {
      // 1. Predict velocity using ILU(0).
      // u* = F_hat^{-1} r_u
      prec_F.vmult(dst.block(0), src.block(0));

      // 2. Calculate pressure correction.
      // dp = S_hat^{-1} (r_p - B u*)
      B->vmult(tmp_p, dst.block(0));
      tmp_p.sadd(-1.0, src.block(1));
      S_direct.vmult(dst.block(1), tmp_p);

      // 3. Correct velocity.
      // u = F_hat^{-1} (F u* - B^T dp)

      // Calculate F u*.
      F->vmult(tmp_u, dst.block(0));

      // Calculate B^T dp.
      Bt->vmult(tmp_Bt_p, dst.block(1));

      // Calculate F u* - B^T dp.
      tmp_u -= tmp_Bt_p;

      // Apply the approximate velocity inverse.
      prec_F.vmult(dst.block(0), tmp_u);
    }
  
  private:
    const SparseMatrix<double> *Bt = nullptr;
    const SparseMatrix<double> *B  = nullptr;
    const SparseMatrix<double> *F = nullptr;
  
    SparseILU<double> prec_F;
    Vector<double>       Dinv;
    SparsityPattern      S_pattern;
    SparseMatrix<double> S;
    SparseDirectUMFPACK  S_direct;
  
    mutable Vector<double> tmp_u, tmp_p;
    mutable Vector<double> tmp_Bt_p;
  };
  */

} // namespace Preconditioners