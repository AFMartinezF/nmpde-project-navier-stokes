#pragma once

#include <deal.II/lac/block_vector.h>
#include <deal.II/lac/sparse_matrix.h>
#include <deal.II/lac/sparse_ilu.h>
#include <deal.II/lac/sparse_direct.h>
#include <deal.II/lac/sparsity_pattern.h>
#include <deal.II/lac/vector.h>

namespace Preconditioners
{
  using namespace dealii;

  // Available preconditioners.
  enum class Type
  {
    Identity,
    SIMPLE,
    aSIMPLE
  };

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

} // namespace Preconditioners