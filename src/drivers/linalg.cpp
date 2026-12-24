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
  const double eps = std::numeric_limits<double>::epsilon();
  for (int l = 0; l < n; ++l) {
    int iter = 0;
    int m;
    do {
      for (m = l; m < n - 1; ++m) {
        const double dd = std::fabs(d[static_cast<size_t>(m)]) + std::fabs(d[static_cast<size_t>(m + 1)]);
        if (std::fabs(e[static_cast<size_t>(m)]) <= eps * dd) break;
      }
      if (m != l) {
        if (iter++ == 60) return l + 1;
        double g = (d[static_cast<size_t>(l + 1)] - d[static_cast<size_t>(l)]) / (2.0 * e[static_cast<size_t>(l)]);
        double r = pythag(g, 1.0);
        g = d[static_cast<size_t>(m)] - d[static_cast<size_t>(l)] + e[static_cast<size_t>(l)] / (g + (g >= 0.0 ? std::fabs(r) : -std::fabs(r)));
        double s = 1.0, c = 1.0, p = 0.0;
        int i;
        for (i = m - 1; i >= l; --i) {
          double f = s * e[static_cast<size_t>(i)];
          const double b = c * e[static_cast<size_t>(i)];
          r = pythag(f, g);
          e[static_cast<size_t>(i + 1)] = r;
          if (r == 0.0) {
            d[static_cast<size_t>(i + 1)] -= p;
            e[static_cast<size_t>(m)] = 0.0;
            break;
          }
          s = f / r;
          c = g / r;
          g = d[static_cast<size_t>(i + 1)] - p;
          r = (d[static_cast<size_t>(i)] - g) * s + 2.0 * c * b;
          p = s * r;
          d[static_cast<size_t>(i + 1)] = g + p;
          g = c * r - b;
          for (int k = 0; k < n; ++k) {
            f = z(k, i + 1);
            z(k, i + 1) = s * z(k, i) + c * f;
            z(k, i) = c * z(k, i) - s * f;
          }
        }
        if (r == 0.0 && i >= l) continue;
        d[static_cast<size_t>(l)] -= p;
        e[static_cast<size_t>(l)] = g;
        e[static_cast<size_t>(m)] = 0.0;
      }
    } while (m != l);
  }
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

int eigh(int n, double* A, double* w, int) {
  BITE_LA_TRY_AVX2(eigh(n, A, w, 0));
  return fallback::eigh(n, A, w);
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
