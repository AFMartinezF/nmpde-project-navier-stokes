#ifndef PRECONDITIONERS_HPP
#define PRECONDITIONERS_HPP

#include <deal.II/lac/block_vector.h>
#include <deal.II/lac/precondition.h>
#include <deal.II/lac/sparse_ilu.h>
#include <deal.II/lac/sparse_matrix.h>
#include <deal.II/lac/trilinos_parallel_block_vector.h>
#include <deal.II/lac/trilinos_precondition.h>
#include <deal.II/lac/trilinos_sparse_matrix.h>
#include <deal.II/lac/trilinos_vector.h>
#include <deal.II/lac/vector.h>

#include <Teuchos_ParameterList.hpp>
#include <ml_MultiLevelPreconditioner.h>
#include <umfpack.h>

#include <chrono>
#include <map>
#include <string_view>
#include <vector>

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

  // Direct LU solver, calls the UMFPACK library without its iterative refinement
  // The refinement makes each solve about 4 times slower and a preconditioner does not need it,
  // the deal.II class SparseDirectUMFPACK has no option to turn it off
  class DirectSolver {
  public:
    DirectSolver() = default;
    DirectSolver(const DirectSolver &) = delete;
    DirectSolver &operator=(const DirectSolver &) = delete;
    ~DirectSolver(){ umfpack_dl_free_numeric(&numeric); }

    // Copy the matrix to the column format of UMFPACK and factorize it
    void initialize(const dealii::SparseMatrix<double> &A){
      std::vector<SuiteSparse_long> rows, cols;
      std::vector<double> entries;
      for (unsigned int i = 0; i < A.m(); ++i)
        for (dealii::SparseMatrix<double>::const_iterator entry = A.begin(i); entry != A.end(i);
             ++entry){
          rows.push_back(i);
          cols.push_back(entry->column());
          entries.push_back(entry->value());
        }

      const SuiteSparse_long n = A.m();
      col_start.resize(n + 1);
      row_index.resize(entries.size());
      values.resize(entries.size());
      int status = umfpack_dl_triplet_to_col(n, n, entries.size(), rows.data(), cols.data(),
                                             entries.data(), col_start.data(), row_index.data(),
                                             values.data(), nullptr);
      AssertThrow(status == UMFPACK_OK, dealii::ExcMessage("UMFPACK could not copy the matrix."));

      umfpack_dl_defaults(control);
      control[UMFPACK_IRSTEP] = 0;

      void *symbolic = nullptr;
      umfpack_dl_free_numeric(&numeric);
      status = umfpack_dl_symbolic(n, n, col_start.data(), row_index.data(), values.data(),
                                   &symbolic, control, nullptr);
      AssertThrow(status == UMFPACK_OK, dealii::ExcMessage("UMFPACK symbolic step failed."));
      status = umfpack_dl_numeric(col_start.data(), row_index.data(), values.data(), symbolic,
                                  &numeric, control, nullptr);
      umfpack_dl_free_symbolic(&symbolic);
      AssertThrow(status == UMFPACK_OK, dealii::ExcMessage("UMFPACK factorization failed."));
    }

    // Compute dst = A^{-1} src
    void vmult(dealii::Vector<double> &dst, const dealii::Vector<double> &src) const {
      const int status = umfpack_dl_solve(UMFPACK_A, col_start.data(), row_index.data(),
                                          values.data(), dst.begin(), src.begin(), numeric,
                                          control, nullptr);
      AssertThrow(status == UMFPACK_OK, dealii::ExcMessage("UMFPACK solve failed."));
    }

  private:
    std::vector<SuiteSparse_long> col_start, row_index;
    std::vector<double> values;
    double control[UMFPACK_CONTROL];
    void *numeric = nullptr;
  };

  // Build S = B * diag(weights) * B^T and compute its direct LU factorization
  inline void factorize_schur(DirectSolver &S_direct,
                              const dealii::SparseMatrix<double> &B,
                              const dealii::SparseMatrix<double> &Bt,
                              const dealii::Vector<double> &weights){
    // Empty pattern, mmult replaces it with the correct one
    dealii::SparsityPattern S_pattern(B.m(), B.m(), 1);
    S_pattern.compress();
    dealii::SparseMatrix<double> S(S_pattern);
    B.mmult(S, Bt, weights);
    S_direct.initialize(S);
  }

  // Inverse of the diagonal of F
  inline dealii::Vector<double> inverse_diagonal(const dealii::SparseMatrix<double> &F){
    dealii::Vector<double> Dinv(F.m());
    for (unsigned int i = 0; i < F.m(); ++i) Dinv[i] = 1.0 / F.diag_element(i);
    return Dinv;
  }

  // Approximate SIMPLE, ILU for F and direct LU factorization for the Schur complement S
  class ApproxSimplePreconditioner {
  public:
    void initialize(const dealii::SparseMatrix<double> &F_,
                    const dealii::SparseMatrix<double> &Bt_,
                    const dealii::SparseMatrix<double> &B_){
      Bt = &Bt_;
      B  = &B_;

      // ILU(0) approximation of F^{-1}
      prec_F.initialize(F_);

      // S = B D^{-1} B^T, only the first time
      if (Dinv.size() == 0){
        Dinv = inverse_diagonal(F_);
        factorize_schur(prec_S, B_, Bt_, Dinv);

        tmp_u.reinit(F_.m());
        tmp_p.reinit(B_.m());
      }
    }

    void vmult(dealii::BlockVector<double> &dst, const dealii::BlockVector<double> &src) const {
      add_time_to("orthogonalization");

      // 1. u* = F^{-1} r_u
      prec_F.vmult(dst.block(0), src.block(0));
      add_time_to("ILU solves");

      // 2. dp = S^{-1} (B u* - r_p)
      B->vmult(tmp_p, dst.block(0));
      tmp_p -= src.block(1);
      add_time_to("B and Bt products");
      prec_S.vmult(dst.block(1), tmp_p);
      add_time_to("LU solves");

      // 3. u = u* - D^{-1} B^T dp
      Bt->vmult(tmp_u, dst.block(1));
      tmp_u.scale(Dinv);
      dst.block(0) -= tmp_u;
      add_time_to("B and Bt products");
    }

  private:
    const dealii::SparseMatrix<double> *Bt = nullptr;
    const dealii::SparseMatrix<double> *B  = nullptr;

    dealii::SparseILU<double> prec_F;
    dealii::Vector<double> Dinv;
    DirectSolver prec_S;

    mutable dealii::Vector<double> tmp_u, tmp_p;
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
    void initialize(const dealii::SparseMatrix<double> &F_,
                    const dealii::SparseMatrix<double> &Bt_,
                    const dealii::SparseMatrix<double> &B_){
      Bt = &Bt_;
      B  = &B_;

      // Direct LU factorization of F
      prec_F.initialize(F_);

      // S = B D^{-1} B^T, only the first time
      if (Dinv.size() == 0){
        Dinv = inverse_diagonal(F_);
        factorize_schur(prec_S, B_, Bt_, Dinv);

        tmp_u.reinit(F_.m());
        tmp_p.reinit(B_.m());
      }
    }

    void vmult(dealii::BlockVector<double> &dst, const dealii::BlockVector<double> &src) const {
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
    const dealii::SparseMatrix<double> *Bt = nullptr;
    const dealii::SparseMatrix<double> *B  = nullptr;

    DirectSolver prec_F;
    dealii::Vector<double> Dinv;
    DirectSolver prec_S;

    mutable dealii::Vector<double> tmp_u, tmp_p;
  };

  // Approximate Yosida, uses the lumped mass matrix in the Schur complement S
  class ApproxYosidaPreconditioner {
  public:
    void initialize(const dealii::SparseMatrix<double> &F_,
                    const dealii::SparseMatrix<double> &Bt_,
                    const dealii::SparseMatrix<double> &B_,
                    const dealii::Vector<double> &yosida_weights){
      F  = &F_;
      Bt = &Bt_;
      B  = &B_;

      // ILU approximation of F^{-1}
      prec_F.initialize(F_);

      // S = dt * B * M_lumped^{-1} * B^T, only the first time
      if (tmp_u.size() == 0){
        factorize_schur(prec_S, B_, Bt_, yosida_weights);

        tmp_u.reinit(F_.m());
        tmp_p.reinit(B_.m());
        tmp_Bt_p.reinit(F_.m());
      }
    }

    void vmult(dealii::BlockVector<double> &dst, const dealii::BlockVector<double> &src) const {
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
    const dealii::SparseMatrix<double> *F  = nullptr;
    const dealii::SparseMatrix<double> *Bt = nullptr;
    const dealii::SparseMatrix<double> *B  = nullptr;

    dealii::SparseILU<double> prec_F;
    DirectSolver prec_S;

    mutable dealii::Vector<double> tmp_u;
    mutable dealii::Vector<double> tmp_p;
    mutable dealii::Vector<double> tmp_Bt_p;
  };
}

#endif
