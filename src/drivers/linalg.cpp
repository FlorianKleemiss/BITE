// Dense linear algebra for the density-contracted drivers: MKL wrappers + plain C++ fallback
// (see drivers/linalg.hpp).
#include "drivers/linalg.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

#include "bite/config.hpp"
#include "drivers/parallel.hpp"
#include "math/simd.hpp"

// AVX-512 clone of the built-in product kernel (no BLAS only): x86-64 with clang or GCC, an AVX2 + FMA build or the
// AVX2 + FMA copy of this file in a portable build (core/isa.hpp)
#if !(BITE_HAVE_MKL || BITE_HAVE_OPENBLAS || BITE_HAVE_ACCELERATE) && defined(__x86_64__) && \
    (defined(__clang__) || defined(__GNUC__)) && !defined(_MSC_VER) && !defined(__AVX512F__) && \
    !defined(BITE_NO_AVX512_DISPATCH) && BITE_SIMD_WIDTH == 4 && BITE_SIMD_HW_FMA
#define BITE_LA_AVX512 1
#include <cpuid.h>
#else
#define BITE_LA_AVX512 0
#endif

#if BITE_HAVE_MKL
#include <mkl_cblas.h>
#include <mkl_lapacke.h>
#include <mkl_service.h>
#elif BITE_HAVE_OPENBLAS
#include <cblas.h>
#include <lapacke.h>
static_assert(sizeof(blasint) == sizeof(int) && sizeof(lapack_int) == sizeof(int),
              "BITE needs LP64 OpenBLAS and LAPACKE");
#elif BITE_HAVE_ACCELERATE
#include <Accelerate/Accelerate.h>
#include <Availability.h>
#endif

namespace bite::la {

namespace detail {
/// la::set_avx512_products (test hook). One flag for the baseline and the AVX2 + FMA copy of this file (core/isa.hpp):
/// defined in the baseline object only.
extern std::atomic<bool> g_avx512_products;
}  // namespace detail
#if !defined(BITE_ISA_AVX2_TU)
std::atomic<bool> detail::g_avx512_products{true};
#endif

#if BITE_LA_DISPATCH
namespace avx2 {  // the AVX2 + FMA copies of the routines of this file (core/isa.hpp; no BLAS only)
int cholesky(int n, double* A, int nthreads);
void cholesky_solve(int n, int nrhs, const double* L, double* B, int nthreads);
void trsv_lower(int n, const double* L, bool trans, double* b);
void gemm(bool transA, bool transB, int m, int n, int k, double alpha, const double* A, int lda, const double* B,
          int ldb, double beta, double* C, int ldc, int nthreads);
void syrk_upper(int n, int k, const double* A, int lda, double* C, int ldc, int nthreads);
void gemv(bool trans, int m, int n, double alpha, const double* A, int lda, const double* x, double beta, double* y,
          int nthreads);
void trmm_right_upper(int m, int n, const double* U, double* B, int nthreads);
void trmm_right_upper_tiled(int m, int n, const double* U, double* B, int tile, int nthreads);
void trmm_right_upper_tiled_range(int m, int n, const double* U, double* B, int tile, int q0, int q1, int nthreads);
int invert_lower(int n, double* A, int nthreads);
int cholesky_fixed_tiles(int n, double* A, int nthreads);
int inverse_transpose_lower_fixed(int n, const double* L, double* X, int nthreads);
int eigh(int n, double* A, double* w, int nthreads);
double cholesky_condition(int n, const double* L, double anorm1, int nthreads);
double norm1(int n, const double* A);
}  // namespace avx2
namespace fallback::avx2 {
int cholesky(int n, double* A);
void cholesky_solve(int n, int nrhs, const double* L, double* B);
void gemm(bool transA, bool transB, int m, int n, int k, double alpha, const double* A, int lda, const double* B,
          int ldb, double beta, double* C, int ldc);
void gemv(bool trans, int m, int n, double alpha, const double* A, int lda, const double* x, double beta, double* y);
void trmm_right_upper(int m, int n, const double* U, double* B);
int invert_lower(int n, double* A);
int eigh(int n, double* A, double* w);
double cholesky_condition(int n, const double* L, double anorm1);
}  // namespace fallback::avx2
#endif

namespace {

using std::size_t;

#if BITE_HAVE_ACCELERATE
#if defined(ACCELERATE_NEW_LAPACK) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 130300
using AccelerateInt = __LAPACK_int;
#else
using AccelerateInt = __CLPK_integer;
#endif
static_assert(sizeof(AccelerateInt) == sizeof(int), "BITE needs LP64 Accelerate");
#endif

void require_size(int n) {
  if (n < 0) throw std::invalid_argument("bite::la: negative matrix dimension");
}

inline size_t at(int i, int j, int ld) { return static_cast<size_t>(i) * static_cast<size_t>(ld) + static_cast<size_t>(j); }

/// dot product with four independent accumulators (vectorisable without reassociation flags)
inline double dot(const double* x, const double* y, int n) {
  double s0 = 0, s1 = 0, s2 = 0, s3 = 0;
  int k = 0;
  for (; k + 4 <= n; k += 4) {
    s0 += x[k] * y[k];
    s1 += x[k + 1] * y[k + 1];
    s2 += x[k + 2] * y[k + 2];
    s3 += x[k + 3] * y[k + 3];
  }
  for (; k < n; ++k) s0 += x[k] * y[k];
  return (s0 + s1) + (s2 + s3);
}

#if BITE_HAVE_MKL
/// MKL threads for the current thread during one call (thread-local setting, restored afterwards).
struct BlasThreads {
  int old = -1;
  explicit BlasThreads(int nt) {
    if (nt > 0) old = mkl_set_num_threads_local(nt);
  }
  ~BlasThreads() {
    if (old >= 0) mkl_set_num_threads_local(old);
  }
  BlasThreads(const BlasThreads&) = delete;
  BlasThreads& operator=(const BlasThreads&) = delete;
};
#elif BITE_HAVE_ACCELERATE && __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
class BlasThreads {
 public:
  explicit BlasThreads(int nt) noexcept {
    if (nt == 1) {
      if (__builtin_available(macOS 15.0, *)) {
        old_ = BLASGetThreading();
        changed_ = old_ != BLAS_THREADING_SINGLE_THREADED && BLASSetThreading(BLAS_THREADING_SINGLE_THREADED) == 0;
      }
    }
  }
  ~BlasThreads() {
    if (__builtin_available(macOS 15.0, *)) {
      if (changed_) BLASSetThreading(old_);
    }
  }
  BlasThreads(const BlasThreads&) = delete;
  BlasThreads& operator=(const BlasThreads&) = delete;

 private:
  BLAS_THREADING old_{};
  bool changed_ = false;
};
#elif BITE_HAVE_ACCELERATE || BITE_HAVE_OPENBLAS
// Use the caller's BLAS configuration where no per-thread setting is available.
struct BlasThreads {
  explicit BlasThreads(int) noexcept {}
};
#endif

double pythag(double a, double b) {
  const double x = std::fabs(a), y = std::fabs(b);
  if (x > y) return x * std::sqrt(1.0 + (y / x) * (y / x));
  return y == 0.0 ? 0.0 : y * std::sqrt(1.0 + (x / y) * (x / y));
}

/// Implicit QL with Wilkinson shifts (EISPACK tql2) on the symmetric tridiagonal (d, e), e[i] coupling i and i + 1
/// (e[n - 1] = 0, used as scratch): d <- eigenvalues (unordered), Z (n columns, ldz) <- Z times the rotations.
/// Returns 0, or l + 1 if eigenvalue l needed more than 60 iterations.
int tridiagonal_ql(int n, double* d, double* e, double* Z, int ldz) {
  const double eps = std::numeric_limits<double>::epsilon();
  for (int l = 0; l < n; ++l) {
    int iter = 0;
    int m;
    do {
      for (m = l; m < n - 1; ++m) {
        const double dd = std::fabs(d[(m)]) + std::fabs(d[(m + 1)]);
        if (std::fabs(e[(m)]) <= eps * dd) break;
      }
      if (m != l) {
        if (iter++ == 60) return l + 1;
        double g = (d[(l + 1)] - d[(l)]) / (2.0 * e[(l)]);
        double r = pythag(g, 1.0);
        g = d[(m)] - d[(l)] + e[(l)] / (g + (g >= 0.0 ? std::fabs(r) : -std::fabs(r)));
        double s = 1.0, c = 1.0, p = 0.0;
        int i;
        for (i = m - 1; i >= l; --i) {
          double f = s * e[(i)];
          const double b = c * e[(i)];
          r = pythag(f, g);
          e[(i + 1)] = r;
          if (r == 0.0) {
            d[(i + 1)] -= p;
            e[(m)] = 0.0;
            break;
          }
          s = f / r;
          c = g / r;
          g = d[(i + 1)] - p;
          r = (d[(i)] - g) * s + 2.0 * c * b;
          p = s * r;
          d[(i + 1)] = g + p;
          g = c * r - b;
          for (int k = 0; k < n; ++k) {
            f = Z[at(k, i + 1, ldz)];
            Z[at(k, i + 1, ldz)] = s * Z[at(k, i, ldz)] + c * f;
            Z[at(k, i, ldz)] = c * Z[at(k, i, ldz)] - s * f;
          }
        }
        if (r == 0.0 && i >= l) continue;
        d[(l)] -= p;
        e[(l)] = g;
        e[(m)] = 0.0;
      }
    } while (m != l);
  }
  return 0;
}

/// Hager / Higham 1-norm estimate of ||A^-1||_1 for a symmetric A given a solver solve(x) (in place).
template <class Solve>
double inverse_norm1_estimate(int n, Solve&& solve) {
  if (n == 0) return 0.0;
  const size_t un = static_cast<size_t>(n);
  std::vector<double> x(un, 1.0 / n), y(un), z(un);
  double est = 0.0;
  int jlast = -1;
  for (int it = 0; it < 5; ++it) {
    y = x;
    solve(y.data());
    double ny = 0.0;
    for (double v : y) ny += std::fabs(v);
    if (it > 0 && ny <= est) break;
    est = ny;
    for (size_t i = 0; i < un; ++i) z[i] = y[i] >= 0.0 ? 1.0 : -1.0;
    solve(z.data());  // A symmetric: A^-T = A^-1
    int j = 0;
    double zmax = -1.0, ztx = 0.0;
    for (size_t i = 0; i < un; ++i) {
      ztx += z[i] * x[i];
      if (std::fabs(z[i]) > zmax) {
        zmax = std::fabs(z[i]);
        j = static_cast<int>(i);
      }
    }
    if (zmax <= ztx || j == jlast) break;
    std::fill(x.begin(), x.end(), 0.0);
    x[static_cast<size_t>(j)] = 1.0;
    jlast = j;
  }
  // Higham's extra vector guards against the estimator's known failure cases
  for (size_t i = 0; i < un; ++i)
    x[i] = ((i % 2) ? -1.0 : 1.0) * (1.0 + (n > 1 ? static_cast<double>(i) / (n - 1) : 0.0));
  solve(x.data());
  double nx = 0.0;
  for (double v : x) nx += std::fabs(v);
  return std::max(est, 2.0 * nx / (3.0 * n));
}


// Blocked triangular solves of the condition estimate, used with every back end: the off-diagonal updates are spread
// over threads in pieces fixed by n, and each element is updated in the same order whatever the thread count (a
// threaded LAPACK dpotrs is not: with MKL the estimate changed with the thread count, docs/pitfalls.md).
// shortcut: block sizes chosen for the caches of one CPU type (Xeon 8160), not swept (docs/benchmarks.md
// "built-in blocked Cholesky"); other values change only speed and rounding
constexpr int kCondSerial = 128;  // up to this n the plain per-vector solves (fallback::cholesky_condition)
constexpr int kSolveTile = 256;   // diagonal blocks of the blocked triangular solves (condition estimate)
constexpr int kSolveRows = 256;   // rows per task of the forward solve update
constexpr int kSolveCols = 512;   // columns per task of the backward solve update

/// x <- (L L^T)^-1 x in diagonal blocks of kSolveTile; the updates outside the diagonal blocks spread over threads.
void cholesky_solve_blocked(int n, const double* L, double* x, int nthreads) {
  const int nb = kSolveTile, nt = (n + nb - 1) / nb;
  for (int k = 0; k < nt; ++k) {  // L y = x
    const int k0 = k * nb, k1 = std::min(n, k0 + nb);
    for (int i = k0; i < k1; ++i) x[i] = (x[i] - dot(L + at(i, k0, n), x + k0, i - k0)) / L[at(i, i, n)];
    if (k1 == n) break;
    drv::parallel_tasks(static_cast<size_t>((n - k1 + kSolveRows - 1) / kSolveRows), nthreads,
                        [&](size_t t, drv::ThreadState&) {
                          const int i0 = k1 + static_cast<int>(t) * kSolveRows, i1 = std::min(n, i0 + kSolveRows);
                          for (int i = i0; i < i1; ++i) x[i] -= dot(L + at(i, k0, n), x + k0, k1 - k0);
                        });
  }
  for (int k = nt - 1; k >= 0; --k) {  // L^T x = y
    const int k0 = k * nb, k1 = std::min(n, k0 + nb);
    for (int i = k1 - 1; i >= k0; --i) {
      const double xi = x[i] / L[at(i, i, n)];
      x[i] = xi;
      const double* r = L + at(i, 0, n);
      for (int c = k0; c < i; ++c) x[c] -= r[c] * xi;
    }
    if (k0 == 0) break;
    drv::parallel_tasks(static_cast<size_t>((k0 + kSolveCols - 1) / kSolveCols), nthreads,
                        [&](size_t t, drv::ThreadState&) {
                          const int c0 = static_cast<int>(t) * kSolveCols, c1 = std::min(k0, c0 + kSolveCols);
                          for (int i = k0; i < k1; ++i) {
                            const double xi = x[i];
                            const double* r = L + at(i, 0, n);
                            for (int c = c0; c < c1; ++c) x[c] -= r[c] * xi;
                          }
                        });
  }
}
}  // namespace

// =================================================================================================
// fallback (plain C++)
// =================================================================================================
namespace fallback {
BITE_LA_ISA_BEGIN

int cholesky(int n, double* A) {
  BITE_LA_TRY_AVX2(cholesky(n, A));
  require_size(n);
  for (int i = 0; i < n; ++i) {
    double* Li = A + at(i, 0, n);
    for (int j = 0; j <= i; ++j) {
      const double* Lj = A + at(j, 0, n);
      const double s = Li[j] - dot(Li, Lj, j);
      if (i == j) {
        if (!(s > 0.0) || !std::isfinite(s)) return i + 1;
        Li[i] = std::sqrt(s);
      } else {
        Li[j] = s / Lj[j];
      }
    }
  }
  for (int i = 0; i < n; ++i)
    for (int j = i + 1; j < n; ++j) A[at(i, j, n)] = 0.0;
  return 0;
}

void cholesky_solve(int n, int nrhs, const double* L, double* B) {
  BITE_LA_TRY_AVX2(cholesky_solve(n, nrhs, L, B));
  require_size(n);
  require_size(nrhs);
  for (int r = 0; r < nrhs; ++r) {
    double* b = B + static_cast<size_t>(r) * static_cast<size_t>(n);
    trsv_lower(n, L, false, b);
    trsv_lower(n, L, true, b);
  }
}

void gemm(bool transA, bool transB, int m, int n, int k, double alpha, const double* A, int lda, const double* B,
          int ldb, double beta, double* C, int ldc) {
  BITE_LA_TRY_AVX2(gemm(transA, transB, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc));
  require_size(m);
  require_size(n);
  require_size(k);
  for (int i = 0; i < m; ++i) {
    double* c = C + at(i, 0, ldc);
    if (beta == 0.0)
      std::fill(c, c + n, 0.0);
    else if (beta != 1.0)
      for (int j = 0; j < n; ++j) c[j] *= beta;
  }
  if (alpha == 0.0 || k == 0) return;
  // op(B) as a contiguous k x n row-major block
  std::vector<double> bt;
  const double* Bk = B;
  int ldbk = ldb;
  if (transB) {
    bt.resize(static_cast<size_t>(k) * static_cast<size_t>(n));
    for (int p = 0; p < k; ++p)
      for (int j = 0; j < n; ++j) bt[at(p, j, n)] = B[at(j, p, ldb)];
    Bk = bt.data();
    ldbk = n;
  }
  constexpr int kb = 256;  // k blocking keeps a slab of op(B) in cache
  for (int p0 = 0; p0 < k; p0 += kb) {
    const int p1 = std::min(k, p0 + kb);
    for (int i = 0; i < m; ++i) {
      double* c = C + at(i, 0, ldc);
      for (int p = p0; p < p1; ++p) {
        const double a = alpha * (transA ? A[at(p, i, lda)] : A[at(i, p, lda)]);
        if (a == 0.0) continue;
        const double* b = Bk + at(p, 0, ldbk);
        for (int j = 0; j < n; ++j) c[j] += a * b[j];
      }
    }
  }
}

void gemv(bool trans, int m, int n, double alpha, const double* A, int lda, const double* x, double beta, double* y) {
  BITE_LA_TRY_AVX2(gemv(trans, m, n, alpha, A, lda, x, beta, y));
  require_size(m);
  require_size(n);
  if (!trans) {
    for (int i = 0; i < m; ++i) {
      const double s = alpha * dot(A + at(i, 0, lda), x, n);
      y[i] = beta == 0.0 ? s : beta * y[i] + s;
    }
  } else {
    for (int j = 0; j < n; ++j) y[j] = beta == 0.0 ? 0.0 : beta * y[j];
    for (int i = 0; i < m; ++i) {
      const double a = alpha * x[i];
      if (a == 0.0) continue;
      const double* r = A + at(i, 0, lda);
      for (int j = 0; j < n; ++j) y[j] += a * r[j];
    }
  }
}

int eigh(int n, double* A, double* w) {
  BITE_LA_TRY_AVX2(eigh(n, A, w));
  require_size(n);
  if (n == 0) return 0;
  const size_t un = static_cast<size_t>(n);
  auto z = [&](int i, int j) -> double& { return A[at(i, j, n)]; };
  std::vector<double> d(un), e(un);
  // ---- Householder reduction to tridiagonal form, accumulating the transformation in A ----
  for (int i = n - 1; i > 0; --i) {
    const int l = i - 1;
    double h = 0.0, scale = 0.0;
    if (l > 0) {
      for (int k = 0; k < i; ++k) scale += std::fabs(z(i, k));
      if (scale == 0.0) {
        e[static_cast<size_t>(i)] = z(i, l);
      } else {
        for (int k = 0; k < i; ++k) {
          z(i, k) /= scale;
          h += z(i, k) * z(i, k);
        }
        double f = z(i, l);
        double g = f >= 0.0 ? -std::sqrt(h) : std::sqrt(h);
        e[static_cast<size_t>(i)] = scale * g;
        h -= f * g;
        z(i, l) = f - g;
        f = 0.0;
        for (int j = 0; j < i; ++j) {
          z(j, i) = z(i, j) / h;
          g = 0.0;
          for (int k = 0; k <= j; ++k) g += z(j, k) * z(i, k);
          for (int k = j + 1; k < i; ++k) g += z(k, j) * z(i, k);
          e[static_cast<size_t>(j)] = g / h;
          f += e[static_cast<size_t>(j)] * z(i, j);
        }
        const double hh = f / (h + h);
        for (int j = 0; j < i; ++j) {
          f = z(i, j);
          g = e[static_cast<size_t>(j)] - hh * f;
          e[static_cast<size_t>(j)] = g;
          for (int k = 0; k <= j; ++k) z(j, k) -= (f * e[static_cast<size_t>(k)] + g * z(i, k));
        }
      }
    } else {
      e[static_cast<size_t>(i)] = z(i, l);
    }
    d[static_cast<size_t>(i)] = h;
  }
  d[0] = 0.0;
  e[0] = 0.0;
  for (int i = 0; i < n; ++i) {
    if (d[static_cast<size_t>(i)] != 0.0) {
      for (int j = 0; j < i; ++j) {
        double g = 0.0;
        for (int k = 0; k < i; ++k) g += z(i, k) * z(k, j);
        for (int k = 0; k < i; ++k) z(k, j) -= g * z(k, i);
      }
    }
    d[static_cast<size_t>(i)] = z(i, i);
    z(i, i) = 1.0;
    for (int j = 0; j < i; ++j) z(j, i) = z(i, j) = 0.0;
  }
  // ---- implicit QL iteration on the tridiagonal matrix ----
  for (int i = 1; i < n; ++i) e[static_cast<size_t>(i - 1)] = e[static_cast<size_t>(i)];
  e[un - 1] = 0.0;
  if (const int info = tridiagonal_ql(n, d.data(), e.data(), A, n); info != 0) return info;
  // ---- ascending order ----
  std::vector<int> order(un);
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(),
                   [&](int a, int b) { return d[static_cast<size_t>(a)] < d[static_cast<size_t>(b)]; });
  std::vector<double> v(un * un);
  for (int k = 0; k < n; ++k) {
    w[k] = d[static_cast<size_t>(order[static_cast<size_t>(k)])];
    for (int i = 0; i < n; ++i) v[at(i, k, n)] = z(i, order[static_cast<size_t>(k)]);
  }
  std::copy(v.begin(), v.end(), A);
  return 0;
}

double cholesky_condition(int n, const double* L, double anorm1) {
  BITE_LA_TRY_AVX2(cholesky_condition(n, L, anorm1));
  require_size(n);
  return anorm1 * inverse_norm1_estimate(n, [&](double* x) { cholesky_solve(n, 1, L, x); });
}

int invert_lower(int n, double* A) {
  BITE_LA_TRY_AVX2(invert_lower(n, A));
  require_size(n);
  // rows by forward substitution, Y_i = (e_i - sum_{k<i} L_ik Y_k) / L_ii; rows k < i already hold Y_k
  std::vector<double> y(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) {
    const double d = A[at(i, i, n)];
    if (d == 0.0 || !std::isfinite(d)) return i + 1;
    std::fill(y.begin(), y.begin() + i + 1, 0.0);
    y[static_cast<size_t>(i)] = 1.0;
    for (int k = 0; k < i; ++k) {
      const double lik = A[at(i, k, n)];
      const double* yk = A + at(k, 0, n);
      for (int j = 0; j <= k; ++j) y[static_cast<size_t>(j)] -= lik * yk[j];
    }
    const double inv = 1.0 / d;
    for (int j = 0; j <= i; ++j) A[at(i, j, n)] = y[static_cast<size_t>(j)] * inv;
  }
  return 0;
}

void trmm_right_upper(int m, int n, const double* U, double* B) {
  BITE_LA_TRY_AVX2(trmm_right_upper(m, n, U, B));
  require_size(m);
  require_size(n);
  // row by row: out[Q] = sum_{P <= Q} b[P] U[P][Q], as axpys along the rows of U (contiguous)
  std::vector<double> tmp(static_cast<size_t>(n));
  for (int i = 0; i < m; ++i) {
    double* b = B + at(i, 0, n);
    std::copy(b, b + n, tmp.begin());
    std::fill(b, b + n, 0.0);
    for (int p = 0; p < n; ++p) {
      const double a = tmp[static_cast<size_t>(p)];
      const double* u = U + at(p, 0, n);
      for (int q = p; q < n; ++q) b[q] += a * u[q];
    }
  }
}

BITE_LA_ISA_END
}  // namespace fallback

// =================================================================================================
// dispatching front end
// =================================================================================================

#if !defined(BITE_ISA_AVX2_TU)  // baseline only (no arithmetic)
bool have_mkl() noexcept { return BITE_HAVE_MKL != 0; }

void release_buffers() noexcept {
#if BITE_HAVE_MKL
  mkl_free_buffers();
#endif
}

bool set_avx512_products(bool enabled) noexcept {
#if BITE_LA_AVX512 || BITE_LA_DISPATCH
  return detail::g_avx512_products.exchange(enabled);
#else
  (void)enabled;
  return false;
#endif
}
#endif

BITE_LA_ISA_BEGIN
void trsv_lower(int n, const double* L, bool trans, double* b) {
  BITE_LA_TRY_AVX2(trsv_lower(n, L, trans, b));
  require_size(n);
  if (!trans) {
    for (int i = 0; i < n; ++i) b[i] = (b[i] - dot(L + at(i, 0, n), b, i)) / L[at(i, i, n)];
  } else {
    for (int i = n - 1; i >= 0; --i) {
      const double xi = b[i] / L[at(i, i, n)];
      b[i] = xi;
      const double* r = L + at(i, 0, n);
      for (int k = 0; k < i; ++k) b[k] -= r[k] * xi;
    }
  }
}

double norm1(int n, const double* A) {
  BITE_LA_TRY_AVX2(norm1(n, A));
  require_size(n);
  std::vector<double> col(static_cast<size_t>(n), 0.0);
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j) col[static_cast<size_t>(j)] += std::fabs(A[at(i, j, n)]);
  double m = 0.0;
  for (double c : col) m = std::max(m, c);
  return m;
}

#if BITE_HAVE_MKL || BITE_HAVE_OPENBLAS || BITE_HAVE_ACCELERATE

int cholesky(int n, double* A, int nthreads) {
  require_size(n);
  if (n == 0) return 0;
  // a NaN / Inf input must not reach LAPACK as "positive definite"
  for (int i = 0; i < n; ++i)
    if (!std::isfinite(A[at(i, i, n)])) return i + 1;
  BlasThreads g(nthreads);
#if BITE_HAVE_ACCELERATE
  char upper = 'U';
  AccelerateInt dim = n, info = 0;
  dpotrf_(&upper, &dim, A, &dim, &info);
#else
  const lapack_int info = LAPACKE_dpotrf(LAPACK_ROW_MAJOR, 'L', n, A, n);
#endif
  if (info < 0) throw std::invalid_argument("bite::la::cholesky: invalid argument to dpotrf");
  if (info > 0) return static_cast<int>(info);
  for (int i = 0; i < n; ++i) {
    if (!std::isfinite(A[at(i, i, n)])) return i + 1;
    for (int j = i + 1; j < n; ++j) A[at(i, j, n)] = 0.0;
  }
  return 0;
}

void cholesky_solve(int n, int nrhs, const double* L, double* B, int nthreads) {
  require_size(n);
  require_size(nrhs);
  if (n == 0 || nrhs == 0) return;
  BlasThreads g(nthreads);
  // row-major lower L == column-major upper U = L^T; B = column-major n x nrhs
#if BITE_HAVE_ACCELERATE
  char upper = 'U';
  AccelerateInt dim = n, rhs = nrhs, info = 0;
  // The legacy Accelerate interface takes a mutable pointer for the read-only factor.
  dpotrs_(&upper, &dim, &rhs, const_cast<double*>(L), &dim, B, &dim, &info);
#else
  const lapack_int info = LAPACKE_dpotrs(LAPACK_COL_MAJOR, 'U', n, nrhs, L, n, B, n);
#endif
  if (info != 0) throw std::invalid_argument("bite::la::cholesky_solve: dpotrs failed");
}

void gemm(bool transA, bool transB, int m, int n, int k, double alpha, const double* A, int lda, const double* B,
          int ldb, double beta, double* C, int ldc, int nthreads) {
  require_size(m);
  require_size(n);
  require_size(k);
  if (m == 0 || n == 0) return;
  if (k == 0 || alpha == 0.0) {
    fallback::gemm(transA, transB, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
    return;
  }
  BlasThreads g(nthreads);
  cblas_dgemm(CblasRowMajor, transA ? CblasTrans : CblasNoTrans, transB ? CblasTrans : CblasNoTrans, m, n, k, alpha, A,
              lda, B, ldb, beta, C, ldc);
}

void syrk_upper(int n, int k, const double* A, int lda, double* C, int ldc, int nthreads) {
  require_size(n);
  require_size(k);
  if (n == 0) return;
  BlasThreads g(nthreads);
  cblas_dsyrk(CblasRowMajor, CblasUpper, CblasNoTrans, n, k, 1.0, A, lda, 0.0, C, ldc);
}

int invert_lower(int n, double* A, int nthreads) {
  require_size(n);
  if (n == 0) return 0;
  BlasThreads g(nthreads);
#if BITE_HAVE_ACCELERATE
  char upper = 'U', nonunit = 'N';
  AccelerateInt dim = n, info = 0;
  dtrtri_(&upper, &nonunit, &dim, A, &dim, &info);
  return static_cast<int>(info);
#else
  return static_cast<int>(LAPACKE_dtrtri(LAPACK_ROW_MAJOR, 'L', 'N', n, A, n));
#endif
}

void trmm_right_upper(int m, int n, const double* U, double* B, int nthreads) {
  require_size(m);
  require_size(n);
  if (m == 0 || n == 0) return;
  BlasThreads g(nthreads);
  cblas_dtrmm(CblasRowMajor, CblasRight, CblasUpper, CblasNoTrans, CblasNonUnit, m, n, 1.0, U, n, B, n);
}

void trmm_right_upper_tiled(int m, int n, const double* U, double* B, int tile, int nthreads) {
  trmm_right_upper_tiled_range(m, n, U, B, tile, 0, n, nthreads);
}

void trmm_right_upper_tiled_range(int m, int n, const double* U, double* B, int tile, int q0, int q1,
                                 int nthreads) {
  require_size(m);
  require_size(n);
  if (q0 < 0 || q0 > q1 || q1 > n) throw std::invalid_argument("bite::la: invalid triangular product column range");
  if (m == 0 || q0 == q1) return;
  if (tile <= 0 || tile >= n) {
    trmm_right_upper(m, n, U, B, nthreads);
    return;
  }
  BlasThreads g(nthreads);
  // column tiles right to left: B[:,J] <- B[:,J] U[J,J] (dtrmm) + B[:,0:j0] U[0:j0,J] (one dgemm). The tiles to the
  // left are still the input when tile J is written, so the product is in place without a buffer.
  for (int t = (q1 - 1) / tile; t >= q0 / tile; --t) {
    const int j0 = t * tile, w = std::min(tile, n - j0);
    cblas_dtrmm(CblasRowMajor, CblasRight, CblasUpper, CblasNoTrans, CblasNonUnit, m, w, 1.0, U + at(j0, j0, n), n,
                B + j0, n);
    if (j0 > 0)
      cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, m, w, j0, 1.0, B, n, U + j0, n, 1.0, B + j0, n);
  }
}

void gemv(bool trans, int m, int n, double alpha, const double* A, int lda, const double* x, double beta, double* y,
          int nthreads) {
  require_size(m);
  require_size(n);
  if (m == 0 || n == 0) {
    fallback::gemv(trans, m, n, alpha, A, lda, x, beta, y);  // empty product: only the beta scaling
    return;
  }
  BlasThreads g(nthreads);
  cblas_dgemv(CblasRowMajor, trans ? CblasTrans : CblasNoTrans, m, n, alpha, A, lda, x, 1, beta, y, 1);
}

int eigh(int n, double* A, double* w, int nthreads) {
  require_size(n);
  if (n == 0) return 0;
  BlasThreads g(nthreads);
#if BITE_HAVE_ACCELERATE
  char vectors = 'V', upper = 'U';
  AccelerateInt dim = n, info = 0, lwork = -1, liwork = -1, iquery = 0;
  double query = 0.0;
  dsyevd_(&vectors, &upper, &dim, A, &dim, w, &query, &lwork, &iquery, &liwork, &info);
  if (info != 0) throw std::invalid_argument("bite::la::eigh: dsyevd workspace query failed");
  if (!(query >= 1.0 && query <= std::numeric_limits<AccelerateInt>::max()) || iquery < 1)
    throw std::length_error("bite::la::eigh: dsyevd workspace exceeds LAPACK limits");
  lwork = static_cast<AccelerateInt>(query);
  liwork = iquery;
  std::vector<double> work(static_cast<size_t>(lwork));
  std::vector<AccelerateInt> iwork(static_cast<size_t>(liwork));
  dsyevd_(&vectors, &upper, &dim, A, &dim, w, work.data(), &lwork, iwork.data(), &liwork, &info);
  if (info == 0) {
    // LAPACK returns column-major eigenvectors. Expose them as columns in a row-major matrix.
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < i; ++j) std::swap(A[at(i, j, n)], A[at(j, i, n)]);
  }
#else
  const lapack_int info = LAPACKE_dsyevd(LAPACK_ROW_MAJOR, 'V', 'L', n, A, n, w);
#endif
  if (info < 0) throw std::invalid_argument("bite::la::eigh: invalid argument to dsyevd");
  return static_cast<int>(info);
}

namespace {
// shortcut: tile sizes of the thread-count independent factorisation and inversion from one sweep on one CPU type
// (AKL007 Xeon 8160, docs/benchmarks.md "fixed-tile metric factorisation"); any value keeps the bits independent of
// the thread count, they only have to depend on n alone
constexpr int kFixedTile = 256;    // cholesky_fixed_tiles: square tiles
constexpr int kFixedRows = 64;     // cholesky_fixed_tiles: rows per panel solve
constexpr int kInverseRows = 64;   // inverse_transpose_lower_fixed: rows of X per solve
}  // namespace

int cholesky_fixed_tiles(int n, double* A, int nthreads) {
  require_size(n);
  const int nb = kFixedTile, pr = kFixedRows;
  if (n <= nb) return cholesky(n, A, 1);
  for (int i = 0; i < n; ++i)
    if (!std::isfinite(A[at(i, i, n)])) return i + 1;
#if !BITE_HAVE_ACCELERATE
  // as cholesky(): LAPACKE_dpotrf rejects a NaN anywhere in the lower triangle with an argument error, which the
  // tiles below would only see for the diagonal tiles
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < i; ++j)
      if (std::isnan(A[at(i, j, n)])) throw std::invalid_argument("bite::la::cholesky: invalid argument to dpotrf");
#endif
  const int nt = (n + nb - 1) / nb;
  std::vector<double> D;
  std::vector<std::pair<int, int>> upd;
  for (int k = 0; k < nt; ++k) {
    const int k0 = k * nb, kw = std::min(nb, n - k0);
    // diagonal tile: sequential dpotrf on a contiguous copy
    D.assign(static_cast<size_t>(kw) * static_cast<size_t>(kw), 0.0);
    for (int i = 0; i < kw; ++i) std::copy(A + at(k0 + i, k0, n), A + at(k0 + i, k0 + i + 1, n), D.data() + at(i, 0, kw));
    if (const int info = cholesky(kw, D.data(), 1); info != 0) return k0 + info;
    for (int i = 0; i < kw; ++i) std::copy(D.data() + at(i, 0, kw), D.data() + at(i, i + 1, kw), A + at(k0 + i, k0, n));
    if (k + 1 == nt) break;
    // tiles below: A[i,k] <- A[i,k] L_kk^-T, in fixed pieces of pr rows
    const double* Lkk = A + at(k0, k0, n);
    const int r0 = k0 + kw, npiece = (n - r0 + pr - 1) / pr;
    drv::parallel_tasks(static_cast<size_t>(npiece), nthreads, [&](size_t p, drv::ThreadState&) {
      const int i0 = r0 + static_cast<int>(p) * pr, iw = std::min(pr, n - i0);
      BlasThreads g(1);
      cblas_dtrsm(CblasRowMajor, CblasRight, CblasLower, CblasTrans, CblasNonUnit, iw, kw, 1.0, Lkk, n, A + at(i0, k0, n),
                  n);
    });
    // trailing tiles (i, j), k < j <= i: A[i,j] -= A[i,k] A[j,k]^T (each tile by one call, updates in k order)
    upd.clear();
    for (int i = k + 1; i < nt; ++i)
      for (int j = k + 1; j <= i; ++j) upd.emplace_back(i, j);
    drv::parallel_tasks(upd.size(), nthreads, [&](size_t t, drv::ThreadState&) {
      const int i0 = upd[t].first * nb, j0 = upd[t].second * nb;
      const int iw = std::min(nb, n - i0), jw = std::min(nb, n - j0);
      BlasThreads g(1);
      if (i0 == j0)
        cblas_dsyrk(CblasRowMajor, CblasLower, CblasNoTrans, iw, kw, -1.0, A + at(i0, k0, n), n, 1.0, A + at(i0, i0, n), n);
      else
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, iw, jw, kw, -1.0, A + at(i0, k0, n), n, A + at(j0, k0, n), n,
                    1.0, A + at(i0, j0, n), n);
    });
  }
  for (int i = 0; i + 1 < n; ++i) std::fill(A + at(i, i + 1, n), A + at(i + 1, 0, n), 0.0);
  return 0;
}

int inverse_transpose_lower_fixed(int n, const double* L, double* X, int nthreads) {
  require_size(n);
  for (int i = 0; i < n; ++i) {
    const double d = L[at(i, i, n)];
    if (d == 0.0 || !std::isfinite(d)) return i + 1;
  }
  const int rb = kInverseRows, nblk = (n + rb - 1) / rb;
  // rows J = [j0, j0 + jw) of X: X[J, j0:] L[j0:, j0:]^T = I[J, j0:] (X[J, :j0] = 0); largest blocks first
  drv::parallel_tasks(static_cast<size_t>(nblk), nthreads, [&](size_t b, drv::ThreadState&) {
    const int j0 = static_cast<int>(b) * rb, jw = std::min(rb, n - j0);
    double* Xb = X + at(j0, 0, n);
    std::fill(Xb, Xb + static_cast<size_t>(jw) * static_cast<size_t>(n), 0.0);
    for (int r = 0; r < jw; ++r) Xb[at(r, j0 + r, n)] = 1.0;
    {
      BlasThreads g(1);
      cblas_dtrsm(CblasRowMajor, CblasRight, CblasLower, CblasTrans, CblasNonUnit, jw, n - j0, 1.0, L + at(j0, j0, n), n,
                  Xb + j0, n);
    }
    for (int r = 1; r < jw; ++r) std::fill(Xb + at(r, j0, n), Xb + at(r, j0 + r, n), 0.0);
  });
  return 0;
}

#else  // Built-in implementation

namespace {
namespace sd = bite::simd;

// Blocked kernels of the built-in factorisation, inverse root and condition estimate (no BLAS). Every output element
// is computed by one thread in an order fixed by n alone, so the bits do not depend on nthreads.
// shortcut: block sizes chosen for the caches of one CPU type (Xeon 8160: 32 KiB L1, 1 MiB L2), not swept (one
// setting timed, docs/benchmarks.md "built-in blocked Cholesky"); other values change only speed and rounding
constexpr int kTile = 128;        // square tiles of the factorisation, column tiles of X = L^-T
constexpr int kSubTile = 32;      // tiles of the sequential diagonal-tile factorisation
constexpr int kPanelRows = 64;    // rows per task of the panel solve
constexpr int kInvRows = 64;      // rows of X = L^-T per task
constexpr int kKc = 256;          // k blocking of the tile product (packed panel of 8 x 256 doubles in L1)
constexpr int kNR = 8;            // columns of a register tile
constexpr int kNV = kNR / sd::width < 1 ? 1 : kNR / sd::width;  // vectors per tile row
constexpr int kMR = std::clamp(12 / kNV, 1, 6);  // rows of a register tile: 12 accumulator vectors with AVX2
constexpr int kRB = 8 * sd::width;               // rows per chunk of the triangular solve: 8 accumulator vectors
static_assert(kNR % sd::width == 0 || sd::width > kNR, "register tile width");

/// n doubles of v, 64-byte aligned (v is resized to n + 7), for the packed operands of the products below
/// (trmm_rn_blocked, gemm_blocked). A packed panel row (kNR doubles = 64 bytes) is then one cache line: vector loads
/// from a panel 16 or 32 bytes off a line are split across two lines, which cost the triangular product about 20 % on
/// a Xeon 8160 (malloc gives either, depending on the program's heap). Only the speed depends on it, never the bits.
double* aligned64(std::vector<double>& v, std::size_t n) {
  v.resize(n + 7);
  const std::uintptr_t p = reinterpret_cast<std::uintptr_t>(v.data());
  return v.data() + ((64 - p % 64) % 64) / sizeof(double);
}

/// Bp[(jb * kc + p) * kNR + c] = B[jb * kNR + c][p] for the n rows of B (row-major, ldb); rows beyond n are zero.
void pack_rows(int n, int kc, const double* B, int ldb, double* Bp) {
  for (int jb = 0; jb * kNR < n; ++jb) {
    double* d = Bp + static_cast<size_t>(jb) * static_cast<size_t>(kc) * kNR;
    const int nc = std::min(kNR, n - jb * kNR);
    for (int c = 0; c < kNR; ++c) {
      if (c < nc) {
        const double* b = B + at(jb * kNR + c, 0, ldb);
        for (int p = 0; p < kc; ++p) d[p * kNR + c] = b[p];
      } else {
        for (int p = 0; p < kc; ++p) d[p * kNR + c] = 0.0;
      }
    }
  }
}

/// C[r][c] -= sum_p A[r][p] Bp[p][c] for r < MR, c < nc: one register tile, one fused chain per element.
template <int MR>
void tile_nt(int kc, const double* A, int lda, const double* Bp, double* C, int ldc, int nc) {
  sd::vd acc[MR][kNV];
  BITE_UNROLL_FULL for (int r = 0; r < MR; ++r)
    BITE_UNROLL_FULL for (int v = 0; v < kNV; ++v) acc[r][v] = sd::set1(0.0);
  for (int p = 0; p < kc; ++p) {
    sd::vd b[kNV];
    BITE_UNROLL_FULL for (int v = 0; v < kNV; ++v) b[v] = sd::load(Bp + p * kNR + v * sd::width);
    BITE_UNROLL_FULL for (int r = 0; r < MR; ++r) {
      const sd::vd a = sd::set1(A[at(r, p, lda)]);
      BITE_UNROLL_FULL for (int v = 0; v < kNV; ++v) acc[r][v] = sd::fmadd(a, b[v], acc[r][v]);
    }
  }
  if (nc == kNR) {
    BITE_UNROLL_FULL for (int r = 0; r < MR; ++r)
      BITE_UNROLL_FULL for (int v = 0; v < kNV; ++v) {
        double* c = C + at(r, v * sd::width, ldc);
        sd::store(c, sd::load(c) - acc[r][v]);
      }
  } else {
    for (int r = 0; r < MR; ++r) {
      double t[kNV * sd::width];
      for (int v = 0; v < kNV; ++v) sd::store(t + v * sd::width, acc[r][v]);
      for (int c = 0; c < nc; ++c) C[at(r, c, ldc)] -= t[c];
    }
  }
}

template <int R>
void tile_nt_rows(int rows, int kc, const double* A, int lda, const double* Bp, double* C, int ldc, int nc) {
  if constexpr (R >= 1) {
    if (rows == R)
      tile_nt<R>(kc, A, lda, Bp, C, ldc, nc);
    else
      tile_nt_rows<R - 1>(rows, kc, A, lda, Bp, C, ldc, nc);
  }
}

/// C (m x n, ldc) -= A (m x k, lda) B (n x k, ldb)^T. lower (square diagonal tile, m == n): only the register tiles
/// that touch the lower triangle are computed (elements above the diagonal inside them are written too).
void gemm_nt_sub(int m, int n, int k, const double* A, int lda, const double* B, int ldb, double* C, int ldc, bool lower,
                 std::vector<double>& buf) {
  if (m <= 0 || n <= 0 || k <= 0) return;
  const int njb = (n + kNR - 1) / kNR;
  for (int p0 = 0; p0 < k; p0 += kKc) {
    const int kc = std::min(kKc, k - p0);
    buf.resize(static_cast<size_t>(njb) * static_cast<size_t>(kc) * kNR);
    pack_rows(n, kc, B + p0, ldb, buf.data());
    for (int jb = 0; jb < njb; ++jb) {
      const int j0 = jb * kNR, nc = std::min(kNR, n - j0);
      const double* bp = buf.data() + static_cast<size_t>(jb) * static_cast<size_t>(kc) * kNR;
      int i = lower ? j0 : 0;
      for (; i + kMR <= m; i += kMR) tile_nt<kMR>(kc, A + at(i, p0, lda), lda, bp, C + at(i, j0, ldc), ldc, nc);
      if (i < m) tile_nt_rows<kMR - 1>(m - i, kc, A + at(i, p0, lda), lda, bp, C + at(i, j0, ldc), ldc, nc);
    }
  }
}

/// A (m x k, lda) <- A L^-T for the lower-triangular k x k L (ldl, nonzero diagonal): X L^T = A column by column, in
/// chunks of kRB rows held transposed (one vector lane per row).
void trsm_rlt(int m, int k, const double* L, int ldl, double* A, int lda, std::vector<double>& buf) {
  if (m <= 0 || k <= 0) return;
  constexpr int RV = kRB / sd::width;
  buf.resize(static_cast<size_t>(k) * kRB);
  double* P = buf.data();
  for (int i0 = 0; i0 < m; i0 += kRB) {
    const int rb = std::min(kRB, m - i0);
    for (int r = 0; r < kRB; ++r) {
      const double* a = A + at(i0 + std::min(r, rb - 1), 0, lda);
      for (int p = 0; p < k; ++p) P[p * kRB + r] = r < rb ? a[p] : 0.0;
    }
    for (int j = 0; j < k; ++j) {
      const double* lj = L + at(j, 0, ldl);
      sd::vd acc[RV];
      BITE_UNROLL_FULL for (int v = 0; v < RV; ++v) acc[v] = sd::load(P + j * kRB + v * sd::width);
      for (int p = 0; p < j; ++p) {
        const sd::vd l = sd::set1(-lj[p]);
        BITE_UNROLL_FULL for (int v = 0; v < RV; ++v) acc[v] = sd::fmadd(l, sd::load(P + p * kRB + v * sd::width), acc[v]);
      }
      const sd::vd d = sd::set1(lj[j]);
      BITE_UNROLL_FULL for (int v = 0; v < RV; ++v) sd::store(P + j * kRB + v * sd::width, acc[v] / d);
    }
    for (int r = 0; r < rb; ++r) {
      double* a = A + at(i0 + r, 0, lda);
      for (int p = 0; p < k; ++p) a[p] = P[p * kRB + r];
    }
  }
}

/// Unblocked Cholesky of the lower triangle (lda), as fallback::cholesky without the final zeroing.
int potrf_unblocked(int n, double* A, int lda) {
  for (int i = 0; i < n; ++i) {
    double* Li = A + at(i, 0, lda);
    for (int j = 0; j <= i; ++j) {
      const double* Lj = A + at(j, 0, lda);
      const double s = Li[j] - dot(Li, Lj, j);
      if (i == j) {
        if (!(s > 0.0) || !std::isfinite(s)) return i + 1;
        Li[i] = std::sqrt(s);
      } else {
        Li[j] = s / Lj[j];
      }
    }
  }
  return 0;
}

/// Sequential blocked Cholesky (kSubTile columns per step) of one diagonal tile; strict upper triangle garbage.
int potrf_serial(int n, double* A, int lda, std::vector<double>& buf) {
  for (int k0 = 0; k0 < n; k0 += kSubTile) {
    const int kw = std::min(kSubTile, n - k0), r0 = k0 + kw;
    if (const int info = potrf_unblocked(kw, A + at(k0, k0, lda), lda); info != 0) return k0 + info;
    if (r0 == n) break;
    trsm_rlt(n - r0, kw, A + at(k0, k0, lda), lda, A + at(r0, k0, lda), lda, buf);
    gemm_nt_sub(n - r0, n - r0, kw, A + at(r0, k0, lda), lda, A + at(r0, k0, lda), lda, A + at(r0, r0, lda), lda, true,
                buf);
  }
  return 0;
}


// ---- products without BLAS: B <- B U (U upper triangular) and the general product ------------------------------------
// C = A Bp in register tiles kMR x kNR over k chunks of kKc (Bp: a packed panel of kNR columns): per element one fused
// chain over the chunk, added to the element after the chunk (stored by its first chunk). The chunk boundaries depend
// on k alone, never on the rows, columns or column range of a call, so the bits of an element do not depend on how the
// rows are split into calls or tasks (nor on the thread count).
// shortcut: block sizes chosen for the caches of one CPU type (Xeon 8160: 32 KiB L1, 1 MiB L2), one setting timed
// (docs/benchmarks.md "built-in B-tensor product"); other values change only speed (kKc also the rounding)
constexpr int kProdRows = 128;    // rows per pass (A block kProdRows x kKc in L2)
constexpr int kGemmCols = 2048;   // columns of op(B) packed per pass of the general product (kKc x 2048 in L2 / L3)
constexpr double kGemmSmall = 32.0 * 32.0 * 32.0;  // m n k up to this: fallback::gemm (packing would dominate)

/// C[r][c] = (first ? 0 : C[r][c]) + sum_p A[r][p] Bp[p][c] for r < MR, c < nc.
template <int MR>
void tile_nn(int kc, const double* A, int lda, const double* Bp, double* C, int ldc, int nc, bool first) {
  sd::vd acc[MR][kNV];
  BITE_UNROLL_FULL for (int r = 0; r < MR; ++r)
    BITE_UNROLL_FULL for (int v = 0; v < kNV; ++v) acc[r][v] = sd::set1(0.0);
  for (int p = 0; p < kc; ++p) {
    sd::vd b[kNV];
    BITE_UNROLL_FULL for (int v = 0; v < kNV; ++v) b[v] = sd::load(Bp + p * kNR + v * sd::width);
    BITE_UNROLL_FULL for (int r = 0; r < MR; ++r) {
      const sd::vd a = sd::set1(A[at(r, p, lda)]);
      BITE_UNROLL_FULL for (int v = 0; v < kNV; ++v) acc[r][v] = sd::fmadd(a, b[v], acc[r][v]);
    }
  }
  if (nc == kNR) {
    BITE_UNROLL_FULL for (int r = 0; r < MR; ++r)
      BITE_UNROLL_FULL for (int v = 0; v < kNV; ++v) {
        double* c = C + at(r, v * sd::width, ldc);
        sd::store(c, first ? acc[r][v] : sd::load(c) + acc[r][v]);
      }
  } else {
    for (int r = 0; r < MR; ++r) {
      double t[kNV * sd::width];
      for (int v = 0; v < kNV; ++v) sd::store(t + v * sd::width, acc[r][v]);
      for (int c = 0; c < nc; ++c) C[at(r, c, ldc)] = first ? t[c] : C[at(r, c, ldc)] + t[c];
    }
  }
}

template <int R>
void tile_nn_rows(int rows, int kc, const double* A, int lda, const double* Bp, double* C, int ldc, int nc, bool first) {
  if constexpr (R >= 1) {
    if (rows == R)
      tile_nn<R>(kc, A, lda, Bp, C, ldc, nc, first);
    else
      tile_nn_rows<R - 1>(rows, kc, A, lda, Bp, C, ldc, nc, first);
  }
}

/// tile_nn over rows [0, m): the kNR columns of one packed panel.
void panel_nn(int m, int kc, const double* A, int lda, const double* Bp, double* C, int ldc, int nc, bool first) {
  int i = 0;
  for (; i + kMR <= m; i += kMR) tile_nn<kMR>(kc, A + at(i, 0, lda), lda, Bp, C + at(i, 0, ldc), ldc, nc, first);
  if (i < m) tile_nn_rows<kMR - 1>(m - i, kc, A + at(i, 0, lda), lda, Bp, C + at(i, 0, ldc), ldc, nc, first);
}

// AVX-512 clone of the product kernel, chosen at run time by CPUID as the StoredJK row kernels (stored_jk.cpp), only
// in an AVX2 + FMA build (BITE_LA_AVX512 at the top; else, or with BITE_AVX512_DISPATCH=OFF, the kernel above alone),
// whose simd::fmadd is the same fused operation. A register tile of 8 rows covers two adjacent full panels (16
// columns, one 512-bit vector each), and every element is the same fused chain over the same rows of the same chunk
// as in tile_nn (the first panel stops at its own last row), so the bits equal those of tile_nn, also for non-finite
// inputs. la::set_avx512_products(false) switches the clone off (test hook).
#if BITE_LA_AVX512
#if defined(__clang__)
#define BITE_LA_TARGET_V4 __attribute__((target("arch=x86-64-v4")))
#else
#define BITE_LA_TARGET_V4 __attribute__((target("avx512f,avx512cd,avx512bw,avx512dq,avx512vl")))
#endif
typedef double v8d __attribute__((vector_size(64)));

BITE_LA_TARGET_V4 inline v8d v8_fma(v8d a, v8d b, v8d c) {
#if BITE_SIMD_HAS_BUILTIN(__builtin_elementwise_fma)
  return __builtin_elementwise_fma(a, b, c);
#else
  v8d r;
  for (int l = 0; l < 8; ++l) r[l] = __builtin_fma(a[l], b[l], c[l]);
  return r;
#endif
}

/// tile_nn for MR rows and the 2 kNR columns of the panels B0 (rows [0, kc0)) and B1 (rows [0, kc)), both full,
/// kc0 <= kc
template <int MR>
BITE_LA_TARGET_V4 void tile2_v4(int kc0, int kc, const double* A, int lda, const double* B0, const double* B1, double* C,
                                int ldc, bool first) {
  static_assert(kNR == 8, "one 512-bit vector per panel row");
  v8d acc0[MR], acc1[MR];
  BITE_UNROLL_FULL for (int r = 0; r < MR; ++r) acc0[r] = acc1[r] = v8d{0, 0, 0, 0, 0, 0, 0, 0};
  int p = 0;
  for (; p < kc0; ++p) {
    v8d b0, b1;
    std::memcpy(&b0, B0 + p * kNR, sizeof b0);
    std::memcpy(&b1, B1 + p * kNR, sizeof b1);
    BITE_UNROLL_FULL for (int r = 0; r < MR; ++r) {
      const double x = A[at(r, p, lda)];
      const v8d a = {x, x, x, x, x, x, x, x};
      acc0[r] = v8_fma(a, b0, acc0[r]);
      acc1[r] = v8_fma(a, b1, acc1[r]);
    }
  }
  for (; p < kc; ++p) {  // the diagonal rows of the second panel only (at most kNR)
    v8d b1;
    std::memcpy(&b1, B1 + p * kNR, sizeof b1);
    BITE_UNROLL_FULL for (int r = 0; r < MR; ++r) {
      const double x = A[at(r, p, lda)];
      const v8d a = {x, x, x, x, x, x, x, x};
      acc1[r] = v8_fma(a, b1, acc1[r]);
    }
  }
  BITE_UNROLL_FULL for (int r = 0; r < MR; ++r) {
    double* c = C + at(r, 0, ldc);
    v8d c0 = acc0[r], c1 = acc1[r];
    if (!first) {
      v8d o0, o1;
      std::memcpy(&o0, c, sizeof o0);
      std::memcpy(&o1, c + kNR, sizeof o1);
      c0 = o0 + acc0[r];
      c1 = o1 + acc1[r];
    }
    std::memcpy(c, &c0, sizeof c0);
    std::memcpy(c + kNR, &c1, sizeof c1);
  }
}

template <int R>
BITE_LA_TARGET_V4 void tile2_v4_rows(int rows, int kc0, int kc, const double* A, int lda, const double* B0,
                                     const double* B1, double* C, int ldc, bool first) {
  if constexpr (R >= 1) {
    if (rows == R)
      tile2_v4<R>(kc0, kc, A, lda, B0, B1, C, ldc, first);
    else
      tile2_v4_rows<R - 1>(rows, kc0, kc, A, lda, B0, B1, C, ldc, first);
  }
}

/// panel_nn for the two full panels B0 (rows [0, kc0)) and B1 (rows [0, kc)): columns [0, 2 kNR) of C
BITE_LA_TARGET_V4 void panel2_v4(int m, int kc0, int kc, const double* A, int lda, const double* B0, const double* B1,
                                 double* C, int ldc, bool first) {
  int i = 0;
  for (; i + 8 <= m; i += 8) tile2_v4<8>(kc0, kc, A + at(i, 0, lda), lda, B0, B1, C + at(i, 0, ldc), ldc, first);
  if (i < m) tile2_v4_rows<7>(m - i, kc0, kc, A + at(i, 0, lda), lda, B0, B1, C + at(i, 0, ldc), ldc, first);
}

/// AVX-512 F/CD/BW/DQ/VL on this CPU with their register state enabled by the OS (as stored_jk.cpp)
bool cpu_x86_64_v4() {
  unsigned a = 0, b = 0, c = 0, d = 0;
  if (!__get_cpuid(1, &a, &b, &c, &d) || !(c & (1u << 27))) return false;  // OSXSAVE
  unsigned lo = 0, hi = 0;
  __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
  (void)hi;
  if ((lo & 0xE6u) != 0xE6u) return false;
  if (!__get_cpuid_count(7, 0, &a, &b, &c, &d)) return false;
  const unsigned need = (1u << 16) | (1u << 17) | (1u << 28) | (1u << 30) | (1u << 31);
  return (b & need) == need;
}
bool cpu_v4() {
  static const bool v4 = cpu_x86_64_v4();
  return v4;
}
bool use_v4() { return cpu_v4() && detail::g_avx512_products.load(std::memory_order_relaxed); }
#else
bool use_v4() { return false; }
void panel2_v4(int, int, int, const double*, int, const double*, const double*, double*, int, bool) {}
#endif

/// Bp[p][cc] = U[p0 + p][c0 + cc] for p < kk, cc < nc and p0 + p <= c0 + cc (upper triangle), else exactly 0.
void pack_upper(int kk, const double* U, int n, int p0, int c0, int nc, double* Bp) {
  if (nc == kNR && p0 + kk - 1 <= c0) {  // above the diagonal block: whole rows
    for (int p = 0; p < kk; ++p) std::copy(U + at(p0 + p, c0, n), U + at(p0 + p, c0 + kNR, n), Bp + p * kNR);
    return;
  }
  for (int p = 0; p < kk; ++p) {
    const double* u = U + at(p0 + p, c0, n);
    double* d = Bp + p * kNR;
    for (int cc = 0; cc < kNR; ++cc) d[cc] = cc < nc && p0 + p <= c0 + cc ? u[cc] : 0.0;
  }
}

/// B (m x n, row-major) <- B U for the upper-triangular n x n U (only the upper triangle is read). Only the kNR-column
/// blocks intersecting [q0, q1) are computed. The k chunks run from the last to the first: chunk [p0, p1) reads input
/// columns [p0, p1) (copied first) and adds into columns >= p0, which no later (lower) chunk reads, so the product is in
/// place. An element q sums its chunks from the one containing q downwards.
void trmm_rn_blocked(int m, int n, const double* U, double* B, int q0, int q1) {
  const bool v4 = use_v4();
  std::vector<double> abuf, bbuf;
  double* const bp = aligned64(bbuf, 2 * static_cast<size_t>(kKc) * kNR);
  double* const bp1 = bp + static_cast<size_t>(kKc) * kNR;
  double* a = nullptr;
  for (int i0 = 0; i0 < m; i0 += kProdRows) {
    const int mb = std::min(kProdRows, m - i0);
    double* Bi = B + at(i0, 0, n);
    for (int c = (q1 - 1) / kKc; c >= 0; --c) {
      const int p0 = c * kKc, p1 = std::min(n, p0 + kKc), kw = p1 - p0;
      a = aligned64(abuf, static_cast<size_t>(mb) * static_cast<size_t>(kw));
      for (int r = 0; r < mb; ++r) std::copy(Bi + at(r, p0, n), Bi + at(r, p1, n), a + at(r, 0, kw));
      for (int j0 = std::max(p0, q0) / kNR * kNR; j0 < q1;) {
        // AVX-512: panel pairs starting at an even panel (a pair never straddles a chunk), both full and needed
        const bool pair = v4 && j0 % (2 * kNR) == 0 && j0 + kNR < q1 && n - j0 >= 2 * kNR;
        const int nc = std::min(kNR, n - j0), kk0 = std::min(p1, j0 + nc) - p0;
        pack_upper(kk0, U, n, p0, j0, nc, bp);
        if (pair) {  // the second panel runs over up to kNR more rows (its diagonal block), the first one does not
          const int kk1 = std::min(p1, j0 + 2 * kNR) - p0;
          pack_upper(kk1, U, n, p0, j0 + kNR, kNR, bp1);
          panel2_v4(mb, kk0, kk1, a, kw, bp, bp1, Bi + j0, n, j0 < p1);
          j0 += 2 * kNR;
        } else {
          panel_nn(mb, kk0, a, kw, bp, Bi + j0, n, nc, j0 < p1);
          j0 += kNR;
        }
      }
    }
  }
}

/// trmm_rn_blocked in tasks of kProdRows rows (the same bits for every nthreads).
void trmm_rn(int m, int n, const double* U, double* B, int q0, int q1, int nthreads) {
  if (m == 0 || q0 == q1) return;
  const int nblk = (m + kProdRows - 1) / kProdRows;
  if (nblk == 1 || nthreads == 1) {
    trmm_rn_blocked(m, n, U, B, q0, q1);
    return;
  }
  drv::parallel_tasks(static_cast<size_t>(nblk), nthreads, [&](size_t b, drv::ThreadState&) {
    const int i0 = static_cast<int>(b) * kProdRows;
    trmm_rn_blocked(std::min(kProdRows, m - i0), n, U, B + at(i0, 0, n), q0, q1);
  });
}

/// C += alpha op(A) op(B) (C m x n, ldc): op(B) packed in kNR-column panels of kGemmCols columns and kKc rows,
/// alpha op(A) in blocks of kProdRows x kKc; the chunks of k in ascending order.
void gemm_blocked(bool transA, bool transB, int m, int n, int k, double alpha, const double* A, int lda, const double* B,
                  int ldb, double* C, int ldc) {
  const bool v4 = use_v4();
  std::vector<double> abuf, bbuf;
  for (int j0 = 0; j0 < n; j0 += kGemmCols) {
    const int nw = std::min(kGemmCols, n - j0), njb = (nw + kNR - 1) / kNR;
    for (int p0 = 0; p0 < k; p0 += kKc) {
      const int kw = std::min(kKc, k - p0);
      double* const b = aligned64(bbuf, static_cast<size_t>(njb) * static_cast<size_t>(kw) * kNR);
      for (int jb = 0; jb < njb; ++jb) {
        double* d = b + static_cast<size_t>(jb) * static_cast<size_t>(kw) * kNR;
        const int c0 = j0 + jb * kNR, nc = std::min(kNR, n - c0);
        for (int p = 0; p < kw; ++p)
          for (int cc = 0; cc < kNR; ++cc)
            d[p * kNR + cc] = cc >= nc ? 0.0 : transB ? B[at(c0 + cc, p0 + p, ldb)] : B[at(p0 + p, c0 + cc, ldb)];
      }
      for (int i0 = 0; i0 < m; i0 += kProdRows) {
        const int mb = std::min(kProdRows, m - i0);
        double* const a = aligned64(abuf, static_cast<size_t>(mb) * static_cast<size_t>(kw));
        for (int r = 0; r < mb; ++r)
          for (int p = 0; p < kw; ++p)
            a[at(r, p, kw)] = alpha * (transA ? A[at(p0 + p, i0 + r, lda)] : A[at(i0 + r, p0 + p, lda)]);
        const double* bj = b;
        const size_t panel = static_cast<size_t>(kw) * kNR;
        for (int jb = 0; jb < njb;) {
          const int c0 = j0 + jb * kNR;
          if (v4 && n - c0 >= 2 * kNR && jb + 1 < njb) {
            panel2_v4(mb, kw, kw, a, kw, bj + jb * panel, bj + (jb + 1) * panel, C + at(i0, c0, ldc), ldc, false);
            jb += 2;
          } else {
            panel_nn(mb, kw, a, kw, bj + jb * panel, C + at(i0, c0, ldc), ldc, std::min(kNR, n - c0), false);
            ++jb;
          }
        }
      }
    }
  }
}
}  // namespace

int cholesky(int n, double* A, int) {
  BITE_LA_TRY_AVX2(cholesky(n, A, 0));
  return fallback::cholesky(n, A);
}
void cholesky_solve(int n, int nrhs, const double* L, double* B, int) {
  BITE_LA_TRY_AVX2(cholesky_solve(n, nrhs, L, B, 0));
  fallback::cholesky_solve(n, nrhs, L, B);
}
void gemm(bool transA, bool transB, int m, int n, int k, double alpha, const double* A, int lda, const double* B,
          int ldb, double beta, double* C, int ldc, int) {
  BITE_LA_TRY_AVX2(gemm(transA, transB, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc, 0));
  require_size(m);
  require_size(n);
  require_size(k);
  if (static_cast<double>(m) * static_cast<double>(n) * static_cast<double>(k) <= kGemmSmall) {
    fallback::gemm(transA, transB, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
    return;
  }
  for (int i = 0; i < m; ++i) {
    double* c = C + at(i, 0, ldc);
    if (beta == 0.0)
      std::fill(c, c + n, 0.0);
    else if (beta != 1.0)
      for (int j = 0; j < n; ++j) c[j] *= beta;
  }
  if (alpha != 0.0) gemm_blocked(transA, transB, m, n, k, alpha, A, lda, B, ldb, C, ldc);
}
void gemv(bool trans, int m, int n, double alpha, const double* A, int lda, const double* x, double beta, double* y,
          int) {
  BITE_LA_TRY_AVX2(gemv(trans, m, n, alpha, A, lda, x, beta, y, 0));
  fallback::gemv(trans, m, n, alpha, A, lda, x, beta, y);
}
void trmm_right_upper(int m, int n, const double* U, double* B, int nthreads) {
  BITE_LA_TRY_AVX2(trmm_right_upper(m, n, U, B, nthreads));
  require_size(m);
  require_size(n);
  trmm_rn(m, n, U, B, 0, n, nthreads);
}
void trmm_right_upper_tiled(int m, int n, const double* U, double* B, int, int nthreads) {
  BITE_LA_TRY_AVX2(trmm_right_upper_tiled(m, n, U, B, 0, nthreads));
  trmm_right_upper(m, n, U, B, nthreads);
}
void trmm_right_upper_tiled_range(int m, int n, const double* U, double* B, int, int q0, int q1, int nthreads) {
  BITE_LA_TRY_AVX2(trmm_right_upper_tiled_range(m, n, U, B, 0, q0, q1, nthreads));
  require_size(m);
  require_size(n);
  if (q0 < 0 || q0 > q1 || q1 > n) throw std::invalid_argument("bite::la: invalid triangular product column range");
  trmm_rn(m, n, U, B, q0, q1, nthreads);
}
int invert_lower(int n, double* A, int) {
  BITE_LA_TRY_AVX2(invert_lower(n, A, 0));
  return fallback::invert_lower(n, A);
}

int cholesky_fixed_tiles(int n, double* A, int nthreads) {
  BITE_LA_TRY_AVX2(cholesky_fixed_tiles(n, A, nthreads));
  require_size(n);
  if (n <= kTile) return fallback::cholesky(n, A);
  // right-looking over kTile tiles: diagonal tile (sequential, blocked), panel solve in pieces of kPanelRows rows,
  // trailing tile updates; the first failing pivot is reported as by fallback::cholesky (NaN / Inf propagate to it)
  const int nb = kTile, nt = (n + nb - 1) / nb;
  std::vector<double> dbuf;
  std::vector<std::pair<int, int>> upd;
  for (int k = 0; k < nt; ++k) {
    const int k0 = k * nb, kw = std::min(nb, n - k0), r0 = k0 + kw;
    double* Akk = A + at(k0, k0, n);
    if (const int info = potrf_serial(kw, Akk, n, dbuf); info != 0) return k0 + info;
    if (r0 == n) break;
    drv::parallel_tasks(static_cast<size_t>((n - r0 + kPanelRows - 1) / kPanelRows), nthreads,
                        [&](size_t p, drv::ThreadState& ts) {
                          const int i0 = r0 + static_cast<int>(p) * kPanelRows, iw = std::min(kPanelRows, n - i0);
                          trsm_rlt(iw, kw, Akk, n, A + at(i0, k0, n), n, ts.buf);
                        });
    upd.clear();
    for (int i = k + 1; i < nt; ++i)
      for (int j = k + 1; j <= i; ++j) upd.emplace_back(i, j);
    drv::parallel_tasks(upd.size(), nthreads, [&](size_t t, drv::ThreadState& ts) {
      const int i0 = upd[t].first * nb, j0 = upd[t].second * nb;
      const int iw = std::min(nb, n - i0), jw = std::min(nb, n - j0);
      gemm_nt_sub(iw, jw, kw, A + at(i0, k0, n), n, A + at(j0, k0, n), n, A + at(i0, j0, n), n, i0 == j0, ts.buf);
    });
  }
  for (int i = 0; i + 1 < n; ++i) std::fill(A + at(i, i + 1, n), A + at(i + 1, 0, n), 0.0);
  return 0;
}

int inverse_transpose_lower_fixed(int n, const double* L, double* X, int nthreads) {
  BITE_LA_TRY_AVX2(inverse_transpose_lower_fixed(n, L, X, nthreads));
  require_size(n);
  for (int i = 0; i < n; ++i) {
    const double d = L[at(i, i, n)];
    if (d == 0.0 || !std::isfinite(d)) return i + 1;
  }
  if (n <= kTile) {
    std::vector<double> Y(L, L + static_cast<size_t>(n) * static_cast<size_t>(n));
    if (const int info = fallback::invert_lower(n, Y.data()); info != 0) return info;
    for (int P = 0; P < n; ++P)
      for (int Q = 0; Q < n; ++Q) X[at(P, Q, n)] = Q >= P ? Y[at(Q, P, n)] : 0.0;
    return 0;
  }
  // rows J = [j0, j0 + jw) of X: X[J, j0:] L[j0:, j0:]^T = I[J, j0:] (X[J, :j0] = 0), solved in column tiles T:
  // X[J, T] = (I[J, T] - X[J, j0:t0] L[T, j0:t0]^T) L[T, T]^-T; largest row blocks first
  drv::parallel_tasks(static_cast<size_t>((n + kInvRows - 1) / kInvRows), nthreads, [&](size_t b, drv::ThreadState& ts) {
    const int j0 = static_cast<int>(b) * kInvRows, jw = std::min(kInvRows, n - j0);
    double* Xb = X + at(j0, 0, n);
    std::fill(Xb, Xb + static_cast<size_t>(jw) * static_cast<size_t>(n), 0.0);
    for (int r = 0; r < jw; ++r) Xb[at(r, j0 + r, n)] = 1.0;
    for (int t0 = j0; t0 < n;) {
      const int t1 = std::min(n, (t0 / kTile + 1) * kTile);
      gemm_nt_sub(jw, t1 - t0, t0 - j0, Xb + j0, n, L + at(t0, j0, n), n, Xb + t0, n, false, ts.buf);
      trsm_rlt(jw, t1 - t0, L + at(t0, t0, n), n, Xb + t0, n, ts.tmp);
      t0 = t1;
    }
    for (int r = 1; r < jw; ++r) std::fill(Xb + at(r, j0, n), Xb + at(r, j0 + r, n), 0.0);
  });
  return 0;
}

namespace {
// ---- symmetric eigen-decomposition without LAPACK -----------------------------------------------------------------
// The scheme of LAPACK dsyevd: blocked Householder reduction to tridiagonal form (dsytrd / dlatrd, lower triangle),
// Cuppen's divide and conquer on the tridiagonal matrix with deflation and Gu-Eisenstat eigenvectors (dstedc,
// dlaed0-dlaed4), blocked back-transformation with compact WY blocks (dormtr / dlarft / dlarfb). Every partition
// (panels, row blocks, tiles, merge tree, root and column blocks) depends on n alone and every output element is
// computed by one task in an order fixed by n, so the bits do not depend on nthreads.
// shortcut: block sizes chosen for one CPU type (Xeon 8160) from a few settings (docs/benchmarks.md, W52 q15); other
// values change only speed and rounding
constexpr int kEighSmall = 64;    // n up to this: fallback::eigh (tred2 / tql2)
constexpr int kTrdNb = 32;        // reflectors per panel of the reduction
constexpr int kSymvRows = 64;     // row blocks of the symmetric matrix-vector product
constexpr int kSymvSerial = 256;  // panels of fewer rows run in the calling thread (the same bits)
constexpr int kUpdTile = 128;     // tiles of the rank-2k update after a panel
constexpr int kBackNb = 128;      // reflectors per block of the back-transformation (4 panels)
constexpr int kBackCols = 64;     // columns of the eigenvector matrix per task of the back-transformation
constexpr int kDcLeaf = 32;       // largest leaf of the divide-and-conquer tree (implicit QL)
constexpr int kDcRows = 128;      // row blocks of the merge products and permutations
constexpr int kDcRoots = 32;      // roots per task of the secular equation

/// n doubles, not initialised (for buffers whose every element is written before it is read)
std::unique_ptr<double[]> raw_doubles(size_t n) { return std::unique_ptr<double[]>(new double[n]); }

/// Householder vectors of the reduction: panel p holds reflectors k0 = p kTrdNb .. k0 + jb - 1 as rows k0 .. n - 1
/// (row-major, jb columns; v_k[k + 1] = 1 and v_k[i <= k] = 0 stored explicitly), tau[k] for k < n - 1.
struct Reflectors {
  std::vector<double> v;
  std::vector<size_t> off;  // offset of panel p in v
  std::vector<double> tau;
};

/// Blocked reduction of the symmetric A (lower triangle read, row-major, n >= 2) to the tridiagonal T = Q^T A Q,
/// Q = H_0 ... H_{n-2}, H_k = I - tau_k v_k v_k^T: d diagonal, e[k] = T(k + 1, k). The lower triangle of A is
/// overwritten. Panels of kTrdNb columns as dlatrd: per column the symmetric product with the trailing matrix of
/// the panel start (row blocks of kSymvRows, the transposed contributions of a block summed per block and added in
/// block order) corrected by the panel's V and W; after the panel the rank-2k update A -= V W^T + W V^T of the
/// lower kUpdTile tiles with the packed tile product.
void sytrd_blocked(int n, double* A, double* d, double* e, Reflectors& R, int nthreads) {
  const size_t un = static_cast<size_t>(n);
  const int npanel = (n - 1 + kTrdNb - 1) / kTrdNb;
  R.off.assign(static_cast<size_t>(npanel) + 1, 0);
  for (int p = 0; p < npanel; ++p) {
    const int k0 = p * kTrdNb, jb = std::min(kTrdNb, n - 1 - k0);
    R.off[static_cast<size_t>(p) + 1] = R.off[static_cast<size_t>(p)] + static_cast<size_t>(n - k0) * static_cast<size_t>(jb);
  }
  R.v.assign(R.off.back(), 0.0);
  R.tau.assign(un - 1, 0.0);
  const int maxblk = (n + kSymvRows - 1) / kSymvRows + 1;
  const int nteam = drv::resolve_threads(nthreads);
  std::vector<double> W, vv(un), own(un), wv(un), part(static_cast<size_t>(maxblk) * un),
      pq(static_cast<size_t>(maxblk) * 2 * kTrdNb), pd(static_cast<size_t>(maxblk)), px(static_cast<size_t>(maxblk)), P, Qm,
      pc;
  std::vector<std::vector<double>> tbuf(static_cast<size_t>(nteam), std::vector<double>(static_cast<size_t>(kUpdTile) * 2 * kTrdNb));
  std::vector<std::pair<int, int>> upd;
  double* const vj = vv.data();
  for (int p = 0; p < npanel; ++p) {
    const int k0 = p * kTrdNb, jb = std::min(kTrdNb, n - 1 - k0), m = n - k0;
    const int r0u = k0 + jb, mt = n - r0u, k2 = 2 * jb, ntile = (mt + kUpdTile - 1) / kUpdTile;
    double* V = R.v.data() + R.off[static_cast<size_t>(p)];
    W.assign(static_cast<size_t>(m) * static_cast<size_t>(jb), 0.0);
    pc.resize(static_cast<size_t>(jb) * static_cast<size_t>(m));
    P.resize(static_cast<size_t>(mt) * static_cast<size_t>(k2));
    Qm.resize(P.size());
    upd.clear();
    for (int I = ntile - 1; I >= 0; --I)
      for (int J = 0; J <= I; ++J) upd.emplace_back(I, J);
    auto Vr = [&](int i) { return V + at(i - k0, 0, jb); };  // row i (absolute) of the panel
    auto Wr = [&](int i) { return W.data() + at(i - k0, 0, jb); };
    // row blocks of kSymvRows rows (aligned to absolute indices) covering [r, n)
    auto nblocks = [&](int r) { return (n - 1) / kSymvRows - r / kSymvRows + 1; };
    auto block = [&](int r, int b, int& b0, int& b1) {
      b0 = std::max(r, (r / kSymvRows + b) * kSymvRows);
      b1 = std::min(n, (r / kSymvRows + b + 1) * kSymvRows);
    };
    const int nt = m < kSymvSerial ? 1 : nteam;
    // One team per panel. Phases separated by barriers; every partition depends on n and the column only, and every
    // element and partial sum is computed by one thread in a fixed order. Scalars (tau, the dot products' sums) are
    // computed by every thread from the same shared values, so they agree.
    // The team's work is a lambda that the parallel region calls (its omp for constructs are orphaned worksharing
    // constructs of that team): clang outlines a parallel region into a function of its own, which in the AVX2 copy
    // of this source (BITE_BLAS=NONE, cmake/isa_avx2_tu.cpp.in) does not get the target("avx2,fma") of the pragma
    // region, so sd::vd code written directly in the region was an ABI error there (XREV_W8 F1). The lambda is a
    // function defined inside the region and gets the target; tests/isa_dispatch_objs.sh checks that no function of
    // a copy contains SSE (non-VEX) code.
    auto team = [&](int tid) {
      // the panel's columns (lower part) column by column, pc[j m + i - k0] = A(i, k0 + j); A keeps the values of
      // the panel start, which the products of the later columns need
#if BITE_HAVE_OPENMP
#pragma omp for schedule(static)
#endif
      for (int i = k0; i < n; ++i)
        for (int j = 0; j < jb && j <= i - k0; ++j) pc[at(j, i - k0, m)] = A[at(i, k0 + j, n)];
      double a2 = 0.0, tau = 0.0;  // of the previous column
      bool wzero = true;          // previous column had H = I (or there is none)
      for (int j = 0; j < jb; ++j) {
        const int k = k0 + j, s = k + 1;
        double* col = pc.data() + static_cast<size_t>(j) * static_cast<size_t>(m) - k0;  // col[i] = A(i, k)
        if (j > 0) {
          double dot = 0.0;
          for (int b = 0; b < nblocks(k); ++b) dot += pd[static_cast<size_t>(b)];
          a2 = wzero ? 0.0 : -0.5 * tau * dot;
        }
        // phase 1: W(:, j - 1) = w + a2 v, column k with the panel's earlier columns, partial sums of squares
        const double wkl = j > 0 && !wzero ? wv[static_cast<size_t>(k)] + a2 * vj[k] : 0.0;  // W(k, j - 1)
        const int nb1 = nblocks(k);
#if BITE_HAVE_OPENMP
#pragma omp for schedule(static)
#endif
        for (int b = 0; b < nb1; ++b) {
          int i0, i1;
          block(k, b, i0, i1);
          double ss = 0.0;
          for (int i = i0; i < i1; ++i) {
            double* wi = Wr(i);
            if (j > 0) wi[j - 1] = wzero ? 0.0 : wv[static_cast<size_t>(i)] + a2 * vj[i];
            if (j > 0) {
              const double *vi = Vr(i), *vk = Vr(k), *wk = Wr(k);
              double t = 0.0;
              for (int q = 0; q < j; ++q) t += vi[q] * (q == j - 1 ? wkl : wk[q]) + wi[q] * vk[q];
              col[i] -= t;
            }
            if (i > s) ss += col[i] * col[i];
          }
          px[static_cast<size_t>(b)] = ss;
        }
        // phase 2: reflector (dlarfg) for x = A(k+1 .. n-1, k), v
        const double alpha = col[s];
        double xx = 0.0;
        for (int b = 0; b < nb1; ++b) xx += px[static_cast<size_t>(b)];
        wzero = xx == 0.0;
        const double beta = wzero ? alpha : -std::copysign(std::sqrt(alpha * alpha + xx), alpha);
        tau = wzero ? 0.0 : (beta - alpha) / beta;
        const double scal = wzero ? 0.0 : 1.0 / (alpha - beta);
        if (tid == 0) {
          d[k] = col[k];
          e[k] = beta;
          R.tau[static_cast<size_t>(k)] = tau;
        }
        const int nb2 = nblocks(s);
#if BITE_HAVE_OPENMP
#pragma omp for schedule(static)
#endif
        for (int b = 0; b < nb2; ++b) {
          int i0, i1;
          block(s, b, i0, i1);
          for (int i = i0; i < i1; ++i) {
            vj[i] = i == s ? 1.0 : col[i] * scal;
            Vr(i)[j] = vj[i];
          }
        }
        if (wzero) continue;  // H_k = I: W(:, j) = 0 (written in the next phase 1)
        // phase 3: y = A v from the lower triangle over rows s .. n-1: per block its rows' dot products and, in a
        // vector of the block, the transposed contributions of its rows; V^T v and W^T v per block
#if BITE_HAVE_OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
        for (int bt = 0; bt < nb2; ++bt) {
          const int b = nb2 - 1 - bt;  // largest blocks first
          int r0, r1;
          block(s, b, r0, r1);
          double* t = part.data() + static_cast<size_t>(b) * un;  // transposed contributions to rows s .. r1-1
          std::fill(t + s, t + r1, 0.0);
          double* pv = pq.data() + static_cast<size_t>(b) * 2 * kTrdNb;
          std::fill(pv, pv + 2 * j, 0.0);
          constexpr int G = 4, Wd = sd::width;
          int i = r0;
          for (; i + G <= r1; i += G) {
            const double* a[G];
            double vi[G];
            sd::vd acc[G];
            for (int r = 0; r < G; ++r) {
              a[r] = A + at(i + r, 0, n);
              vi[r] = vj[i + r];
              acc[r] = sd::set1(0.0);
            }
            const sd::vd v0 = sd::set1(vi[0]), v1 = sd::set1(vi[1]), v2 = sd::set1(vi[2]), v3 = sd::set1(vi[3]);
            int c = s;
            for (; c + Wd <= i; c += Wd) {
              const sd::vd x = sd::load(vj + c);
              const sd::vd a0 = sd::load(a[0] + c), a1 = sd::load(a[1] + c), a2v = sd::load(a[2] + c), a3 = sd::load(a[3] + c);
              acc[0] = sd::fmadd(a0, x, acc[0]);
              acc[1] = sd::fmadd(a1, x, acc[1]);
              acc[2] = sd::fmadd(a2v, x, acc[2]);
              acc[3] = sd::fmadd(a3, x, acc[3]);
              sd::vd tt = sd::load(t + c);
              tt = sd::fmadd(a0, v0, tt);
              tt = sd::fmadd(a1, v1, tt);
              tt = sd::fmadd(a2v, v2, tt);
              tt = sd::fmadd(a3, v3, tt);
              sd::store(t + c, tt);
            }
            double o[G];
            for (int r = 0; r < G; ++r) {
              o[r] = 0.0;
              for (int l = 0; l < Wd; ++l) o[r] += sd::lane(acc[r], l);
            }
            for (; c < i; ++c) {
              for (int r = 0; r < G; ++r) o[r] += a[r][c] * vj[c];
              for (int r = 0; r < G; ++r) t[c] += a[r][c] * vi[r];
            }
            for (int r = 0; r < G; ++r) {  // the triangle of the diagonal block
              for (int cc = i; cc < i + r; ++cc) {
                o[r] += a[r][cc] * vj[cc];
                t[cc] += a[r][cc] * vi[r];
              }
              o[r] += a[r][i + r] * vi[r];
              own[static_cast<size_t>(i + r)] = o[r];
            }
          }
          for (; i < r1; ++i) {
            const double* a = A + at(i, 0, n);
            const double vi = vj[i];
            double o = 0.0;
            for (int c = s; c < i; ++c) {
              o += a[c] * vj[c];
              t[c] += a[c] * vi;
            }
            own[static_cast<size_t>(i)] = o + a[i] * vi;
          }
          for (int r = r0; r < r1; ++r) {
            const double *vr = Vr(r), *wr = Wr(r);
            for (int q = 0; q < j; ++q) {
              pv[q] += vr[q] * vj[r];
              pv[j + q] += wr[q] * vj[r];
            }
          }
        }
        // phase 4: w = tau (y - V (W^T v) - W (V^T v)), partial sums of w^T v per block
        double tq[2 * kTrdNb];
        for (int q = 0; q < 2 * j; ++q) {
          double sum = 0.0;
          for (int b = 0; b < nb2; ++b) sum += pq[static_cast<size_t>(b) * 2 * kTrdNb + static_cast<size_t>(q)];
          tq[q] = sum;
        }
#if BITE_HAVE_OPENMP
#pragma omp for schedule(static)
#endif
        for (int b = 0; b < nb2; ++b) {
          int r0, r1;
          block(s, b, r0, r1);
          double* y = own.data();
          for (int bb = b; bb < nb2; ++bb) {
            const double* t = part.data() + static_cast<size_t>(bb) * un;
            for (int i = r0; i < r1; ++i) y[i] += t[i];
          }
          double dot = 0.0;
          for (int i = r0; i < r1; ++i) {
            const double *vr = Vr(i), *wr = Wr(i);
            double c = 0.0;
            for (int q = 0; q < j; ++q) c += vr[q] * tq[j + q] + wr[q] * tq[q];
            const double w = tau * (y[i] - c);
            wv[static_cast<size_t>(i)] = w;
            dot += w * vj[i];
          }
          pd[static_cast<size_t>(b)] = dot;
        }
      }
      // last column's W, then the rank-2k update of the trailing lower triangle: A -= [V W] [W V]^T over rows and
      // columns r0u .. n-1 in kUpdTile tiles
      {
        const int k = k0 + jb;  // rows of the last column's w: k .. n-1
        double dot = 0.0;
        for (int b = 0; b < nblocks(k); ++b) dot += pd[static_cast<size_t>(b)];
        a2 = wzero ? 0.0 : -0.5 * tau * dot;
#if BITE_HAVE_OPENMP
#pragma omp for schedule(static)
#endif
        for (int r = 0; r < mt; ++r) {
          const int i = r0u + r;
          double* wi = Wr(i);
          wi[jb - 1] = wzero ? 0.0 : wv[static_cast<size_t>(i)] + a2 * vj[i];
          const double* vi = Vr(i);
          std::copy(vi, vi + jb, P.data() + at(r, 0, k2));
          std::copy(wi, wi + jb, P.data() + at(r, jb, k2));
          std::copy(wi, wi + jb, Qm.data() + at(r, 0, k2));
          std::copy(vi, vi + jb, Qm.data() + at(r, jb, k2));
        }
      }
#if BITE_HAVE_OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
      for (size_t t = 0; t < upd.size(); ++t) {
        const int i0 = upd[t].first * kUpdTile, j0 = upd[t].second * kUpdTile;
        const int iw = std::min(kUpdTile, mt - i0), jw = std::min(kUpdTile, mt - j0);
        gemm_nt_sub(iw, jw, k2, P.data() + at(i0, 0, k2), k2, Qm.data() + at(j0, 0, k2), k2, A + at(r0u + i0, r0u + j0, n), n,
                    i0 == j0, tbuf[static_cast<size_t>(tid)]);
      }
    };
#if BITE_HAVE_OPENMP
#pragma omp parallel num_threads(nt) if (nt > 1)
    team(omp_get_thread_num());
#else
    (void)nt;
    team(0);
#endif
  }
  d[n - 1] = A[at(n - 1, n - 1, n)];
}

/// Z (n x n, row-major) <- Q Z with Q = H_0 ... H_{n-2} of the reduction: blocks of kBackNb reflectors from the last
/// to the first, each as I - V T V^T (T upper triangular, dlarft from V^T V), applied as three products to column
/// blocks of kBackCols columns (one task per column block, all reflector blocks).
void ormtr_back(int n, const Reflectors& R, double* Z, int nthreads) {
  const int nb = (n - 1 + kBackNb - 1) / kBackNb;
  std::vector<std::vector<double>> Vb(static_cast<size_t>(nb)), Tb(static_cast<size_t>(nb));
  drv::parallel_tasks(static_cast<size_t>(nb), nthreads, [&](size_t bt, drv::ThreadState&) {
    const int K0 = static_cast<int>(bt) * kBackNb, b = std::min(kBackNb, n - 1 - K0), mb = n - K0 - 1;
    std::vector<double>& V = Vb[bt];
    V.assign(static_cast<size_t>(mb) * static_cast<size_t>(b), 0.0);
    for (int c = 0; c < b; ++c) {
      const int k = K0 + c, p = k / kTrdNb, k0 = p * kTrdNb, jb = std::min(kTrdNb, n - 1 - k0), jc = k - k0;
      const double* src = R.v.data() + R.off[static_cast<size_t>(p)];
      for (int i = k + 1; i < n; ++i) V[at(i - K0 - 1, c, b)] = src[at(i - k0, jc, jb)];
    }
    std::vector<double> G(static_cast<size_t>(b) * static_cast<size_t>(b), 0.0);
    gemm_blocked(true, false, b, b, mb, 1.0, V.data(), b, V.data(), b, G.data(), b);
    std::vector<double>& T = Tb[bt];
    T.assign(static_cast<size_t>(b) * static_cast<size_t>(b), 0.0);
    for (int j = 0; j < b; ++j) {
      const double tj = R.tau[static_cast<size_t>(K0 + j)];
      T[at(j, j, b)] = tj;
      for (int i = 0; i < j; ++i) {
        double s = 0.0;
        for (int l = i; l < j; ++l) s += T[at(i, l, b)] * G[at(l, j, b)];
        T[at(i, j, b)] = -tj * s;
      }
    }
  });
  const int ncb = (n + kBackCols - 1) / kBackCols;
  drv::parallel_tasks(static_cast<size_t>(ncb), nthreads, [&](size_t ct, drv::ThreadState&) {
    const int c0 = static_cast<int>(ct) * kBackCols, cw = std::min(kBackCols, n - c0);
    std::vector<double> W1, W2;
    for (int bb = nb - 1; bb >= 0; --bb) {
      const int K0 = bb * kBackNb, b = std::min(kBackNb, n - 1 - K0), mb = n - K0 - 1;
      const double *V = Vb[static_cast<size_t>(bb)].data(), *T = Tb[static_cast<size_t>(bb)].data();
      double* Zs = Z + at(K0 + 1, c0, n);
      W1.assign(static_cast<size_t>(b) * static_cast<size_t>(cw), 0.0);
      W2.assign(W1.size(), 0.0);
      gemm_blocked(true, false, b, cw, mb, 1.0, V, b, Zs, n, W1.data(), cw);
      gemm_blocked(false, false, b, cw, b, 1.0, T, b, W1.data(), cw, W2.data(), cw);
      gemm_blocked(false, false, mb, cw, b, -1.0, V, b, W2.data(), cw, Zs, n);
    }
  });
}

/// Root j of the secular equation 1/rho + sum_i w2[i] / (dl[i] - lambda) = 0 (k poles dl ascending, w2 > 0,
/// rho > 0, sum w2 <= 1): lambda and delta[i] = dl[i] - lambda, computed relative to the nearer pole (dlaed4's
/// origin shift) so that the deltas near the root have full relative accuracy. Model steps with the two nearest
/// poles fitted (Bunch-Nielsen-Sorensen) inside a bracket, bisection when a step leaves it or the bracket shrinks
/// too slowly; converged when |f| <= eps times dlaed4's bound of its rounding error.
bool secular_root(int k, int j, const double* dl, const double* w2, double rho, double* delta, double& lambda) {
  const double eps = 0.5 * std::numeric_limits<double>::epsilon(), rhoinv = 1.0 / rho;  // dlamch('E')
  if (k == 1) {
    delta[0] = -rho * w2[0];
    lambda = dl[0] + rho * w2[0];
    return true;
  }
  double wsum = 0.0;
  for (int i = 0; i < k; ++i) wsum += w2[i];
  int K;
  double a, b;
  auto f_at = [&](int org, double tau) {
    double f = rhoinv;
    for (int i = 0; i < k; ++i) f += w2[i] / ((dl[i] - dl[org]) - tau);
    return f;
  };
  if (j < k - 1) {
    const double half = 0.5 * (dl[j + 1] - dl[j]);
    if (f_at(j, half) > 0.0) {
      K = j;
      a = 0.0;
      b = half;
    } else {
      K = j + 1;
      a = -half;
      b = 0.0;
    }
  } else {
    K = k - 1;
    a = 0.0;
    b = rho * wsum;
    if (f_at(K, 0.5 * b) > 0.0)
      b = 0.5 * b;
    else
      a = 0.5 * b;
  }
  const double dK = dl[K];
  for (int i = 0; i < k; ++i) delta[i] = dl[i] - dK;  // shifted poles; delta = shifted - tau at the end
  const int jl = j, jr = j + 1;                    // nearest poles: jl (left, delta < 0), jr (right, if any)
  double tau = 0.5 * (a + b), width = b - a;
  for (int it = 0; it < 400; ++it) {
    double psi = 0.0, dpsi = 0.0, erl = 0.0, phi = 0.0, dphi = 0.0, err = 0.0;
    for (int i = 0; i <= jl; ++i) {
      const double di = delta[i] - tau, t = w2[i] / di;
      psi += t;
      dpsi += t / di;
      erl += psi;
    }
    for (int i = k - 1; i >= jr; --i) {
      const double di = delta[i] - tau, t = w2[i] / di;
      phi += t;
      dphi += t / di;
      err += phi;
    }
    const double f = rhoinv + psi + phi, df = dpsi + dphi;
    const double erretm = 8.0 * (phi - psi) + std::fabs(erl) + err + 2.0 * rhoinv + 3.0 * std::fabs(f) + std::fabs(tau) * df;
    if (std::fabs(f) <= eps * erretm || !std::isfinite(f)) {
      if (!std::isfinite(f)) return false;
      break;
    }
    if (f < 0.0)
      a = tau;
    else
      b = tau;
    // model c + q/(Dl - eta) + s/(Dr - eta) = 0, eta = step from tau
    const double Dl = delta[jl] - tau;
    double eta;
    bool ok = false;
    const double q = dpsi * Dl * Dl, pp = psi - dpsi * Dl;
    if (jr < k) {
      const double Dr = delta[jr] - tau, s = dphi * Dr * Dr, r = phi - dphi * Dr, c = rhoinv + pp + r;
      const double C0 = Dl * Dr * f, B1 = c * (Dl + Dr) + q + s;
      if (c == 0.0) {
        eta = C0 / B1;
        ok = eta > Dl && eta < Dr;
      } else {
        const double disc = B1 * B1 - 4.0 * c * C0;
        if (disc >= 0.0) {
          const double qq = 0.5 * (B1 + std::copysign(std::sqrt(disc), B1));
          const double e1 = qq / c, e2 = qq != 0.0 ? C0 / qq : e1;
          if (e1 > Dl && e1 < Dr) {
            eta = e1;
            ok = true;
          } else if (e2 > Dl && e2 < Dr) {
            eta = e2;
            ok = true;
          }
        }
      }
    } else {
      const double c = rhoinv + pp + phi;
      if (c > 0.0) {
        eta = Dl + q / c;
        ok = eta > Dl;
      }
    }
    double tn = ok ? tau + eta : 0.0;
    if (!ok || !(tn > a && tn < b)) tn = 0.5 * (a + b);
    if (it % 4 == 3) {  // at least a halving of the bracket every four steps
      if (b - a > 0.5 * width) tn = 0.5 * (a + b);
      width = b - a;
    }
    if (tn == tau || b - a <= 2.0 * eps * std::max(std::fabs(a), std::fabs(b))) break;
    tau = tn;
    if (it == 399) return false;
  }
  for (int i = 0; i < k; ++i) delta[i] -= tau;
  lambda = dK + tau;
  return true;
}

/// Merge of the solved halves [lo, mid) and [mid, hi) of the torn tridiagonal matrix (dlaed1-dlaed3): eigenvalues
/// d[lo .. hi) ascending per half on entry, both blocks of Q (row-major, ld n) hold the eigenvectors of the halves;
/// on return d[lo .. hi) ascending and Q[lo .. hi) x [lo .. hi) the eigenvectors of the whole block. beta: the torn
/// off-diagonal element. Returns false if the secular equation failed.
bool dc_merge(int n, int lo, int mid, int hi, double beta, double* d, double* Q, int nthreads) {
  const int N = hi - lo, n1 = mid - lo, n2 = hi - mid;
  const size_t uN = static_cast<size_t>(N);
  const double eps = 0.5 * std::numeric_limits<double>::epsilon();  // LAPACK's dlamch('E')
  const double sg = beta < 0.0 ? -1.0 : 1.0, rho = 2.0 * std::fabs(beta);
  std::vector<double> z(uN), dd(d + lo, d + hi);
  std::vector<int> type(uN), perm(uN);
  for (int c = 0; c < N; ++c) {
    z[static_cast<size_t>(c)] = (c < n1 ? Q[at(mid - 1, lo + c, n)] : sg * Q[at(mid, lo + c, n)]) * 0.70710678118654752440;
    type[static_cast<size_t>(c)] = c < n1 ? 1 : 3;
  }
  {  // sorted order of the poles (stable merge of the two ascending halves)
    int a = 0, b = n1, t = 0;
    while (a < n1 && b < N) perm[static_cast<size_t>(t++)] = dd[static_cast<size_t>(b)] < dd[static_cast<size_t>(a)] ? b++ : a++;
    while (a < n1) perm[static_cast<size_t>(t++)] = a++;
    while (b < N) perm[static_cast<size_t>(t++)] = b++;
  }
  double dmax = 0.0, zmax = 0.0;
  for (int c = 0; c < N; ++c) {
    dmax = std::max(dmax, std::fabs(dd[static_cast<size_t>(c)]));
    zmax = std::max(zmax, std::fabs(z[static_cast<size_t>(c)]));
  }
  const double tol = 8.0 * eps * std::max(dmax, zmax);
  std::vector<int> nd, defl;
  nd.reserve(uN);
  defl.reserve(uN);
  auto rows = [&](int c, int& r0, int& r1) {
    const int t = type[static_cast<size_t>(c)];
    r0 = t == 3 ? mid : lo;
    r1 = t == 1 ? mid : hi;
  };
  if (rho * zmax <= tol) {
    for (int t = 0; t < N; ++t) defl.push_back(perm[static_cast<size_t>(t)]);
  } else {
    int pj = -1;
    for (int t = 0; t < N; ++t) {
      const int c = perm[static_cast<size_t>(t)];
      if (rho * std::fabs(z[static_cast<size_t>(c)]) <= tol) {
        defl.push_back(c);
        continue;
      }
      if (pj < 0) {
        pj = c;
        continue;
      }
      double s = z[static_cast<size_t>(pj)], cc = z[static_cast<size_t>(c)];
      const double tau = pythag(cc, s), tt = dd[static_cast<size_t>(c)] - dd[static_cast<size_t>(pj)];
      cc /= tau;
      s = -s / tau;
      if (std::fabs(tt * cc * s) <= tol) {  // close poles: rotate the weight of pj onto c, deflate pj
        z[static_cast<size_t>(c)] = tau;
        z[static_cast<size_t>(pj)] = 0.0;
        int a0, a1, b0, b1;
        rows(pj, a0, a1);
        rows(c, b0, b1);
        const int r0 = std::min(a0, b0), r1 = std::max(a1, b1);
        for (int r = r0; r < r1; ++r) {
          double* x = Q + at(r, lo + pj, n);
          double* y = Q + at(r, lo + c, n);
          const double xv = *x, yv = *y;
          *x = cc * xv + s * yv;
          *y = cc * yv - s * xv;
        }
        if (type[static_cast<size_t>(pj)] != type[static_cast<size_t>(c)]) type[static_cast<size_t>(pj)] = type[static_cast<size_t>(c)] = 2;
        const double dp = dd[static_cast<size_t>(pj)], dc = dd[static_cast<size_t>(c)];
        dd[static_cast<size_t>(pj)] = dp * cc * cc + dc * s * s;
        dd[static_cast<size_t>(c)] = dp * s * s + dc * cc * cc;
        defl.push_back(pj);
      } else {
        nd.push_back(pj);
      }
      pj = c;
    }
    if (pj >= 0) nd.push_back(pj);
  }
  const int k = static_cast<int>(nd.size());
  const size_t uk = static_cast<size_t>(k);
  std::vector<double> lam(uk);
  const std::unique_ptr<double[]> Vt = raw_doubles(uk * uk);
  if (k > 0) {
    std::vector<double> dl(uk), w2(uk), wz(uk), wh(uk);
    for (int j = 0; j < k; ++j) {
      dl[static_cast<size_t>(j)] = dd[static_cast<size_t>(nd[static_cast<size_t>(j)])];
      wz[static_cast<size_t>(j)] = z[static_cast<size_t>(nd[static_cast<size_t>(j)])];
      w2[static_cast<size_t>(j)] = wz[static_cast<size_t>(j)] * wz[static_cast<size_t>(j)];
    }
    // roots: row j of Vt = delta of root j
    const int nrt = (k + kDcRoots - 1) / kDcRoots;
    std::atomic<bool> fail{false};
    drv::parallel_tasks(static_cast<size_t>(nrt), k < 2 * kDcRoots ? 1 : nthreads, [&](size_t bt, drv::ThreadState&) {
      const int j0 = static_cast<int>(bt) * kDcRoots, j1 = std::min(k, j0 + kDcRoots);
      for (int j = j0; j < j1; ++j)
        if (!secular_root(k, j, dl.data(), w2.data(), rho, Vt.get() + at(j, 0, k), lam[static_cast<size_t>(j)]))
          fail.store(true, std::memory_order_relaxed);
    });
    if (fail.load()) return false;
    // Gu-Eisenstat: the weights for which the computed roots are exact,
    // wh_i^2 = prod_j (lambda_j - dl_i) / prod_{j != i} (dl_j - dl_i), sign of w_i
    drv::parallel_tasks(static_cast<size_t>(nrt), k < 2 * kDcRoots ? 1 : nthreads, [&](size_t bt, drv::ThreadState&) {
      const int i0 = static_cast<int>(bt) * kDcRoots, i1 = std::min(k, i0 + kDcRoots);
      for (int i = i0; i < i1; ++i) wh[static_cast<size_t>(i)] = -Vt[at(i, i, k)];
      for (int jj = 0; jj < k; ++jj) {
        const double* dj = Vt.get() + at(jj, 0, k);
        for (int i = i0; i < i1; ++i)
          if (i != jj) wh[static_cast<size_t>(i)] *= -dj[i] / (dl[static_cast<size_t>(jj)] - dl[static_cast<size_t>(i)]);
      }
      for (int i = i0; i < i1; ++i)
        wh[static_cast<size_t>(i)] = std::copysign(std::sqrt(std::fabs(wh[static_cast<size_t>(i)])), wz[static_cast<size_t>(i)]);
    });
    // eigenvectors of D + rho w w^T: row j of Vt = (wh_i / delta_i) normalised
    drv::parallel_tasks(static_cast<size_t>(nrt), k < 2 * kDcRoots ? 1 : nthreads, [&](size_t bt, drv::ThreadState&) {
      const int j0 = static_cast<int>(bt) * kDcRoots, j1 = std::min(k, j0 + kDcRoots);
      for (int j = j0; j < j1; ++j) {
        double* v = Vt.get() + at(j, 0, k);
        if (k == 1) {
          v[0] = 1.0;
          continue;
        }
        double ss = 0.0;
        for (int i = 0; i < k; ++i) {
          v[i] = wh[static_cast<size_t>(i)] / v[i];
          ss += v[i] * v[i];
        }
        const double sc = 1.0 / std::sqrt(ss);
        for (int i = 0; i < k; ++i) v[i] *= sc;
      }
    });
  }
  // products: rows lo .. mid-1 from the columns with an upper part, rows mid .. hi-1 from those with a lower part
  std::vector<int> top, bot;
  for (int j = 0; j < k; ++j) {
    const int t = type[static_cast<size_t>(nd[static_cast<size_t>(j)])];
    if (t != 3) top.push_back(j);
    if (t != 1) bot.push_back(j);
  }
  const int kt = static_cast<int>(top.size()), kb = static_cast<int>(bot.size()), nde = N - k;
  const std::unique_ptr<double[]> Qt = raw_doubles(static_cast<size_t>(n1) * static_cast<size_t>(kt)),
                                  Qb = raw_doubles(static_cast<size_t>(n2) * static_cast<size_t>(kb)),
                                  Vtop = raw_doubles(static_cast<size_t>(kt) * uk), Vbot = raw_doubles(static_cast<size_t>(kb) * uk),
                                  Dc = raw_doubles(uN * static_cast<size_t>(nde));
  const int nrb1 = (n1 + kDcRows - 1) / kDcRows, nrb = nrb1 + (n2 + kDcRows - 1) / kDcRows;
  const int nth = static_cast<double>(N) * N * std::max(k, 1) < 64.0 * 64.0 * 64.0 ? 1 : nthreads;
  // rows of V for the two products (Vtop[p][jj] = component top[p] of vector jj), 64 rows per task
  const int ntp = (kt + 63) / 64, nbp = (kb + 63) / 64;
  drv::parallel_tasks(static_cast<size_t>(ntp + nbp), nth, [&](size_t bt, drv::ThreadState&) {
    const bool upper = static_cast<int>(bt) < ntp;
    const int p0 = (upper ? static_cast<int>(bt) : static_cast<int>(bt) - ntp) * 64, p1 = std::min(upper ? kt : kb, p0 + 64);
    const std::vector<int>& src = upper ? top : bot;
    double* dst = upper ? Vtop.get() : Vbot.get();
    for (int jj = 0; jj < k; ++jj) {
      const double* v = Vt.get() + at(jj, 0, k);
      for (int p = p0; p < p1; ++p) dst[at(p, jj, k)] = v[src[static_cast<size_t>(p)]];
    }
  });
  auto row_block = [&](int b, int& r0, int& r1) {
    if (b < nrb1) {
      r0 = lo + b * kDcRows;
      r1 = std::min(mid, r0 + kDcRows);
    } else {
      r0 = mid + (b - nrb1) * kDcRows;
      r1 = std::min(hi, r0 + kDcRows);
    }
  };
  // gather (each row block its own rows), then overwrite the block: columns 0 .. k-1 the products, k .. N-1 the
  // deflated columns
  drv::parallel_tasks(static_cast<size_t>(nrb), nth, [&](size_t bt, drv::ThreadState&) {
    int r0, r1;
    row_block(static_cast<int>(bt), r0, r1);
    for (int r = r0; r < r1; ++r) {
      const double* q = Q + at(r, lo, n);
      if (r < mid)
        for (int p = 0; p < kt; ++p) Qt[at(r - lo, p, kt)] = q[nd[static_cast<size_t>(top[static_cast<size_t>(p)])]];
      else
        for (int p = 0; p < kb; ++p) Qb[at(r - mid, p, kb)] = q[nd[static_cast<size_t>(bot[static_cast<size_t>(p)])]];
      for (int t = 0; t < nde; ++t) Dc[at(r - lo, t, nde)] = q[defl[static_cast<size_t>(t)]];
    }
  });
  std::vector<double> vals(uN);
  for (int j = 0; j < k; ++j) vals[static_cast<size_t>(j)] = lam[static_cast<size_t>(j)];
  for (int t = 0; t < nde; ++t) vals[static_cast<size_t>(k + t)] = dd[static_cast<size_t>(defl[static_cast<size_t>(t)])];
  std::vector<int> ord(uN);
  std::iota(ord.begin(), ord.end(), 0);
  std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return vals[static_cast<size_t>(a)] < vals[static_cast<size_t>(b)]; });
  drv::parallel_tasks(static_cast<size_t>(nrb), nth, [&](size_t bt, drv::ThreadState& ts) {
    int r0, r1;
    row_block(static_cast<int>(bt), r0, r1);
    const int rw = r1 - r0;
    for (int r = r0; r < r1; ++r) std::fill(Q + at(r, lo, n), Q + at(r, lo + k, n), 0.0);
    if (k > 0) {
      if (r0 < mid) {
        if (kt > 0)
          gemm_blocked(false, false, rw, k, kt, 1.0, Qt.get() + at(r0 - lo, 0, kt), kt, Vtop.get(), k, Q + at(r0, lo, n), n);
      } else if (kb > 0) {
        gemm_blocked(false, false, rw, k, kb, 1.0, Qb.get() + at(r0 - mid, 0, kb), kb, Vbot.get(), k, Q + at(r0, lo, n), n);
      }
    }
    std::vector<double>& tmp = ts.tmp;
    tmp.resize(uN);
    for (int r = r0; r < r1; ++r) {
      double* q = Q + at(r, lo, n);
      for (int t = 0; t < nde; ++t) q[k + t] = Dc[at(r - lo, t, nde)];
      for (int c = 0; c < N; ++c) tmp[static_cast<size_t>(c)] = q[ord[static_cast<size_t>(c)]];
      std::copy(tmp.begin(), tmp.begin() + N, q);
    }
  });
  for (int c = 0; c < N; ++c) d[lo + c] = vals[static_cast<size_t>(ord[static_cast<size_t>(c)])];
  return true;
}

/// Eigenpairs of the symmetric tridiagonal matrix (d, e), e[i] coupling i and i + 1 (dstedc's divide and conquer):
/// d <- eigenvalues ascending, Q (n x n row-major) <- eigenvectors as columns. Leaves of at most kDcLeaf rows by
/// implicit QL, merges bottom-up (independent merges of a level as tasks, or one merge with its roots and product
/// rows as tasks). Returns 0, or > 0 if an iteration failed.
int stedc(int n, double* d, double* e, double* Q, int nthreads) {
  const size_t un = static_cast<size_t>(n);
  drv::parallel_tasks((un + kDcRows - 1) / kDcRows, nthreads, [&](size_t b, drv::ThreadState&) {
    std::fill(Q + b * kDcRows * un, Q + std::min(un, (b + 1) * kDcRows) * un, 0.0);
  });
  double scale = 0.0;
  for (int i = 0; i < n; ++i) scale = std::max(scale, std::fabs(d[i]));
  for (int i = 0; i + 1 < n; ++i) scale = std::max(scale, std::fabs(e[i]));
  if (!std::isfinite(scale)) return 1;
  if (scale == 0.0) {
    for (int i = 0; i < n; ++i) Q[at(i, i, n)] = 1.0;
    return 0;
  }
  for (int i = 0; i < n; ++i) d[i] /= scale;
  for (int i = 0; i + 1 < n; ++i) e[i] /= scale;
  struct Node {
    int lo, mid, hi;
    double beta;
  };
  std::vector<std::vector<Node>> levels;
  std::vector<std::pair<int, int>> leaves;
  auto build = [&](auto&& self, int lo, int hi, size_t depth) -> void {
    if (hi - lo <= kDcLeaf) {
      leaves.emplace_back(lo, hi);
      return;
    }
    const int mid = lo + (hi - lo) / 2;
    if (levels.size() <= depth) levels.resize(depth + 1);
    levels[depth].push_back({lo, mid, hi, e[mid - 1]});
    self(self, lo, mid, depth + 1);
    self(self, mid, hi, depth + 1);
  };
  build(build, 0, n, 0);
  for (const auto& lv : levels)
    for (const Node& nd : lv) {  // tear: T = diag(T1', T2') + |beta| u u^T
      d[nd.mid - 1] -= std::fabs(nd.beta);
      d[nd.mid] -= std::fabs(nd.beta);
    }
  std::atomic<int> fail{0};
  drv::parallel_tasks(leaves.size(), nthreads, [&](size_t lt, drv::ThreadState& ts) {
    const int lo = leaves[lt].first, hi = leaves[lt].second, s = hi - lo;
    const size_t us = static_cast<size_t>(s);
    std::vector<double>& Z = ts.tmp;
    Z.assign(us * us + 2 * us, 0.0);
    double *dl = Z.data() + us * us, *el = dl + us;
    for (int i = 0; i < s; ++i) {
      dl[i] = d[lo + i];
      el[i] = i + 1 < s ? e[lo + i] : 0.0;
      Z[at(i, i, s)] = 1.0;
    }
    if (const int info = tridiagonal_ql(s, dl, el, Z.data(), s); info != 0) {
      fail.store(lo + info);
      return;
    }
    std::vector<int> ord(us);
    std::iota(ord.begin(), ord.end(), 0);
    std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return dl[a] < dl[b]; });
    for (int c = 0; c < s; ++c) {
      d[lo + c] = dl[ord[static_cast<size_t>(c)]];
      for (int r = 0; r < s; ++r) Q[at(lo + r, lo + c, n)] = Z[at(r, ord[static_cast<size_t>(c)], s)];
    }
  });
  if (fail.load() != 0) return fail.load();
  for (size_t lv = levels.size(); lv-- > 0;) {
    const std::vector<Node>& nodes = levels[lv];
    const bool outer = static_cast<int>(nodes.size()) >= drv::resolve_threads(nthreads);
    if (outer) {
      drv::parallel_tasks(nodes.size(), nthreads, [&](size_t t, drv::ThreadState&) {
        const Node& nd = nodes[t];
        if (!dc_merge(n, nd.lo, nd.mid, nd.hi, nd.beta, d, Q, 1)) fail.store(nd.lo + 1);
      });
    } else {
      for (const Node& nd : nodes)
        if (!dc_merge(n, nd.lo, nd.mid, nd.hi, nd.beta, d, Q, nthreads)) fail.store(nd.lo + 1);
    }
    if (fail.load() != 0) return fail.load();
  }
  for (int i = 0; i < n; ++i) d[i] *= scale;
  return 0;
}
}  // namespace

int eigh(int n, double* A, double* w, int nthreads) {
  BITE_LA_TRY_AVX2(eigh(n, A, w, nthreads));
  require_size(n);
  if (n <= kEighSmall) return fallback::eigh(n, A, w);
  const size_t un = static_cast<size_t>(n);
  // scale into the safe range as dsyevd (only when the largest element is tiny or huge)
  const double safmin = std::numeric_limits<double>::min(), epsl = std::numeric_limits<double>::epsilon();
  const double rmin = std::sqrt(safmin / epsl), rmax = std::sqrt(1.0 / (safmin / epsl));
  double anrm = 0.0;
  bool finite = true;
  for (int i = 0; i < n; ++i)
    for (int j = 0; j <= i; ++j) {
      const double a = std::fabs(A[at(i, j, n)]);
      finite = finite && std::isfinite(a);
      anrm = std::max(anrm, a);
    }
  if (!finite) return 1;  // NaN or Inf in the lower triangle
  double sigma = 1.0;
  if (anrm > 0.0 && anrm < rmin)
    sigma = rmin / anrm;
  else if (anrm > rmax)
    sigma = rmax / anrm;
  if (sigma != 1.0)
    for (int i = 0; i < n; ++i)
      for (int j = 0; j <= i; ++j) A[at(i, j, n)] *= sigma;
  std::vector<double> e(un);
  Reflectors R;
  sytrd_blocked(n, A, w, e.data(), R, nthreads);
  e[un - 1] = 0.0;
  if (const int info = stedc(n, w, e.data(), A, nthreads); info != 0) return info;
  ormtr_back(n, R, A, nthreads);
  if (sigma != 1.0)
    for (int i = 0; i < n; ++i) w[i] /= sigma;
  return 0;
}

void syrk_upper(int n, int k, const double* A, int lda, double* C, int ldc, int nthreads) {
  BITE_LA_TRY_AVX2(syrk_upper(n, k, A, lda, C, ldc, nthreads));
  constexpr int kTile = 48;
  require_size(n);
  require_size(k);
  for (int i = 0; i < n; i += kTile)
    gemm(false, true, std::min(kTile, n - i), n - i, k, 1.0, A + at(i, 0, lda), lda, A + at(i, 0, lda), lda, 0.0,
         C + at(i, i, ldc), ldc, nthreads);
}

#endif

double cholesky_condition(int n, const double* L, double anorm1, int nthreads) {
  BITE_LA_TRY_AVX2(cholesky_condition(n, L, anorm1, nthreads));
  require_size(n);
  if (n <= kCondSerial) return fallback::cholesky_condition(n, L, anorm1);
  return anorm1 * inverse_norm1_estimate(n, [&](double* x) { cholesky_solve_blocked(n, L, x, nthreads); });
}

BITE_LA_ISA_END

}  // namespace bite::la
