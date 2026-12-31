// Thin dense linear-algebra layer for the density-contracted drivers (internal header).
//
// Every routine exists twice:
//   bite::la::xxx            CBLAS and LAPACK when built with MKL, Accelerate or OpenBLAS,
//                              otherwise the plain C++ implementation below;
//   bite::la::fallback::xxx  always the plain C++ implementation (correct, cache-blocked where it
//                              matters, single-threaded). Tests call it directly, also in MKL builds.
//
// Storage: ROW-MAJOR (C order), leading dimension = number of columns unless an ld argument is given.
// Symmetric matrices are stored completely (both triangles); routines that read only one triangle say so.
//
// Threads: the MKL routines take an explicit `nthreads` (<= 0: MKL's own default) applied with
// mkl_set_num_threads_local for the duration of the call only (restored afterwards; global MKL / OpenMP
// state is never changed). Callers inside their own parallel regions pass 1. Accelerate uses its temporary
// single-threaded setting on macOS 15 and later. OpenBLAS uses the caller's existing thread settings.
//
// Sizes are int (LP64 BLAS); the wrappers throw std::invalid_argument for negative sizes. A caller that
// derives a size, leading dimension or product of sizes from size_t converts it with blas_int(), which throws
// instead of wrapping to a wrong (possibly positive) int.
#pragma once

#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>

#include "bite/config.hpp"
#include "core/isa.hpp"

// Without a BLAS the routines below are BITE's own loops, and a portable build compiles linalg.cpp a second time as
// an AVX2 + FMA copy like the integral kernels (core/isa.hpp): its routines then live in the inline namespace avx2.
// With a BLAS there is no copy (the BLAS chooses its own code at run time) and the macros are empty.
#if !(BITE_HAVE_MKL || BITE_HAVE_OPENBLAS || BITE_HAVE_ACCELERATE)
#define BITE_LA_ISA_BEGIN BITE_ISA_BEGIN
#define BITE_LA_ISA_END BITE_ISA_END
#define BITE_LA_TRY_AVX2(call) BITE_ISA_TRY_AVX2(call)
#define BITE_LA_DISPATCH BITE_ISA_DISPATCH
#else
#define BITE_LA_ISA_BEGIN
#define BITE_LA_ISA_END
#define BITE_LA_TRY_AVX2(call) \
  do {                         \
  } while (0)
#define BITE_LA_DISPATCH 0
#endif

namespace bite::la {

/// `n` as the int of the LP64 BLAS / LAPACK interface. Throws std::length_error naming `what` if n > INT_MAX.
inline int blas_int(std::size_t n, const char* what) {
  if (n > static_cast<std::size_t>(std::numeric_limits<int>::max()))
    throw std::length_error(std::string(what) + " = " + std::to_string(n) +
                            " exceeds the 32-bit BLAS integer range (2147483647)");
  return static_cast<int>(n);
}

/// The product a * b as a BLAS int (no overflow in the product either); std::length_error naming `what` if
/// a * b > INT_MAX.
inline int blas_int(std::size_t a, std::size_t b, const char* what) {
  if (b != 0 && a > static_cast<std::size_t>(std::numeric_limits<int>::max()) / b)
    throw std::length_error(std::string(what) + " = " + std::to_string(a) + " x " + std::to_string(b) +
                            " exceeds the 32-bit BLAS integer range (2147483647)");
  return static_cast<int>(a * b);
}

/// true if the MKL path is compiled in.
bool have_mkl() noexcept;

/// Test hook: enables (default) or disables, for the whole process, the AVX-512 clone of the built-in (no BLAS)
/// product kernel of trmm_right_upper* and gemm (run only on CPUs with AVX-512, in AVX2 + FMA builds). The clone gives
/// the same bits as the AVX2 kernel; the hook lets a test compare the two. Returns the previous setting (false where
/// the clone is not compiled in, e.g. with a BLAS). Not for concurrent use with running products. In a portable build
/// without a BLAS the clone belongs to the AVX2 + FMA copy of linalg.cpp (core/isa.hpp); the setting is shared.
bool set_avx512_products(bool enabled) noexcept;

/// Frees the work buffers the BLAS keeps between calls. MKL: mkl_free_buffers(), which releases the idle
/// buffers of its memory manager on every thread (the packing buffers of the level-3 routines, a few MiB
/// per thread that ran one); a buffer in use by a running call is kept. No-op for the other back ends.
void release_buffers() noexcept;

BITE_LA_ISA_BEGIN  // the routines below: AVX2 + FMA copies without a BLAS in portable builds (core/isa.hpp)

/// Cholesky factorisation A = L L^T of a symmetric positive definite n x n matrix (row-major).
/// Reads the LOWER triangle; on success the lower triangle holds L, the strict upper triangle is set
/// to zero. Returns 0 on success, k > 0 if the leading minor of order k is not positive definite
/// (pivot <= 0 or not finite; A is then partially overwritten), like LAPACK's info.
int cholesky(int n, double* A, int nthreads = 0);

/// Solves A X = B with the factor L of cholesky(): B holds nrhs right-hand sides of length n, one after
/// another (B[r*n + i]); overwritten by the solutions.
void cholesky_solve(int n, int nrhs, const double* L, double* B, int nthreads = 0);

/// L x = b (trans = false) or L^T x = b (trans = true) for the lower-triangular L (row-major, n x n,
/// only the lower triangle is read); x overwrites b.
void trsv_lower(int n, const double* L, bool trans, double* b);

/// C = alpha op(A) op(B) + beta C, row-major; op(A) is m x k, op(B) k x n, C m x n.
void gemm(bool transA, bool transB, int m, int n, int k, double alpha, const double* A, int lda, const double* B,
          int ldb, double beta, double* C, int ldc, int nthreads = 0);

/// C = A A^T, the upper triangle (j >= i) only, row-major; A is n x k. The strict lower triangle of C is not touched with a
/// BLAS and unspecified without one (gemm on row tiles).
void syrk_upper(int n, int k, const double* A, int lda, double* C, int ldc, int nthreads = 0);

/// y = alpha op(A) x + beta y, A row-major m x n (op(A) = A: y has m entries; A^T: n entries).
void gemv(bool trans, int m, int n, double alpha, const double* A, int lda, const double* x, double beta, double* y,
          int nthreads = 0);

/// B <- B U in place: B is m x n row-major, U n x n row-major upper triangular (only the upper triangle is
/// read). Half the work of the general product. Without BLAS the zeros below the diagonal are multiplied as well
/// inside 8-column blocks: an Inf or NaN in B then also makes the up to 7 columns left of it in its block NaN.
void trmm_right_upper(int m, int n, const double* U, double* B, int nthreads = 0);

/// Same result as trmm_right_upper (up to rounding), computed in column tiles of width `tile`: one dtrmm on the
/// diagonal tile and one dgemm on everything left of it. tile <= 0 or >= n: plain trmm_right_upper.
void trmm_right_upper_tiled(int m, int n, const double* U, double* B, int tile, int nthreads = 0);
/// Same tiled product, restricted to tiles intersecting [q0, q1). Values inside the range equal the
/// corresponding columns of the full tiled result. Columns outside the range may also be overwritten.
void trmm_right_upper_tiled_range(int m, int n, const double* U, double* B, int tile, int q0, int q1,
                                 int nthreads = 0);

/// In place inverse of the lower-triangular n x n matrix A (row-major; only the lower triangle is read and
/// written). Returns 0, or k > 0 if diagonal element k is zero or not finite.
int invert_lower(int n, double* A, int nthreads = 0);

/// cholesky() in fixed square tiles (the tile size depends on n only): factorisation of the diagonal tile,
/// triangular solve of the tiles below it, update of the trailing tiles, each a single-threaded BLAS call, the
/// independent tile operations of a step spread over nthreads threads. The bits of the result do not depend on
/// nthreads (a multithreaded LAPACK dpotrf changes its blocking and reductions with the thread count).
/// Without BLAS the same scheme with BITE's own kernels (128 tiles, register-tiled updates); n <= 128: cholesky().
int cholesky_fixed_tiles(int n, double* A, int nthreads = 0);

/// X = L^-T for the lower-triangular n x n L (row-major, only the lower triangle is read): X is upper triangular
/// with an exactly zero strict lower triangle. Row blocks of X (fixed, depending on n only) are solved
/// independently with one single-threaded triangular solve each, so the bits do not depend on nthreads.
/// Returns 0, or k > 0 if diagonal element k of L is zero or not finite (X is then unspecified).
/// Without BLAS: the same row blocks, solved in column tiles with BITE's own kernels; n <= 128: invert_lower().
int inverse_transpose_lower_fixed(int n, const double* L, double* X, int nthreads = 0);

/// Eigen-decomposition of a symmetric n x n matrix (row-major, both triangles valid on input).
/// On return w[0..n) holds the eigenvalues in ascending order and A the orthonormal eigenvectors as
/// COLUMNS: A[i*n + k] = component i of eigenvector k. Returns 0, or > 0 if the iteration failed.
/// Without BLAS (n > 64): dsyevd's scheme with BITE's own kernels (blocked Householder reduction, divide and
/// conquer with Gu-Eisenstat eigenvectors, blocked back-transformation); every partition depends on n only, so
/// the bits do not depend on nthreads. NaN or Inf in the lower triangle: returns > 0. n <= 64: fallback::eigh.
int eigh(int n, double* A, double* w, int nthreads = 0);

/// 1-norm condition estimate ||A||_1 ||A^-1||_1 of the SPD matrix whose Cholesky factor is L
/// (Hager / Higham estimator: a lower bound of the true value, usually within a factor of a few);
/// anorm1 = ||A||_1 of the original matrix. Without BLAS (n > 128) the solves are blocked, their off-diagonal
/// updates spread over nthreads threads in pieces fixed by n, so the estimate does not depend on nthreads.
double cholesky_condition(int n, const double* L, double anorm1, int nthreads = 0);

/// ||A||_1 (max column sum of |a_ij|) of a row-major n x n matrix.
double norm1(int n, const double* A);

BITE_LA_ISA_END
namespace fallback {
BITE_LA_ISA_BEGIN
int cholesky(int n, double* A);
void cholesky_solve(int n, int nrhs, const double* L, double* B);
void gemm(bool transA, bool transB, int m, int n, int k, double alpha, const double* A, int lda, const double* B,
          int ldb, double beta, double* C, int ldc);
void gemv(bool trans, int m, int n, double alpha, const double* A, int lda, const double* x, double beta, double* y);
void trmm_right_upper(int m, int n, const double* U, double* B);
int invert_lower(int n, double* A);
/// Householder tridiagonalisation + implicit QL with Wilkinson shifts (EISPACK tred2/tql2 lineage), unblocked
/// and single-threaded (the reference of the tests; the no-BLAS la::eigh for n <= 64).
int eigh(int n, double* A, double* w);
double cholesky_condition(int n, const double* L, double anorm1);
BITE_LA_ISA_END
}  // namespace fallback

}  // namespace bite::la
