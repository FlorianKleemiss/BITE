// bite - RI exchange (K) from a stored B tensor, with rigorous per-orbital screening (LK).
//
//   K[d][mu][nu] = sum_{i in d} w_i sum_Q Z[mu][i][Q] Z[nu][i][Q],   Z[mu][i][Q] = sum_la C[la][i] B[mu la][Q]
//
// i.e. the RI approximation of K[D_d][mu][nu] = sum (mu la|nu si) D_d[la][si] for D_d = sum_i w_i C_i C_i^T
// (conventions of build_jk: no factor 1/2, no sign). B is the tensor of DensityFitter::b_tensor_pairs over a list of
// shell pairs, normally coulomb_3c_significant_pairs; a pair that is not listed counts as zero.
//
//   const auto pairs = coulomb_3c_significant_pairs(orb, aux, exec);
//   std::vector<double> B(pair_blocks_size(orb, aux, pairs));
//   fit.b_tensor_pairs(orb, pairs, B.data());
//   RiExchange rik(orb, fit, pairs, B.data());                 // once per geometry; keeps a pointer to B
//   rik.exchange(1, &nocc, Cocc, K);                           // RHF: K of the spin density Cocc Cocc^T
//   const std::size_t no[2] = {na, nb};                        // UHF: C = [Calpha Cbeta], row-major nbf x (na + nb)
//   rik.exchange(2, no, Cab, Kab);                             // K alpha, K beta
//   rik.exchange_response(1, &nocc, Cocc, npert, Y, V);        // response: K of Cocc Y[p]^T + Y[p] Cocc^T, times Cocc
//
// SCREENING (RiExchangeOptions::threshold = tau). The columns of every density (separately for positive and negative
// weights) are rotated among themselves into a pivoted Cholesky factor of D: exact, not iterative, K unchanged, and
// local in extended molecules. For blocks b of 256 consecutive Q the norms |B[mu la][b]| bound |Z[mu][i][b]| <=
// y[mu][i][b] = sum_la |B[mu la][b]| |C[la][i]|. With t = tau / (4 nblock):
//   1. (mu, i, b) is not computed if y[mu][i][b] max_nu y[nu][i][b] < t            (error of an element per orbital <= t)
//   2. terms la of Z[mu][.][b] are left out while their summed bound times max_nu y < t                       (<= 2 t)
//   3. pairs (mu, nu) of an orbital group are left out if the norms of the computed Z give a product < t       (<= t)
// Summed over the blocks and the r_d columns of density d, for EVERY element, up to rounding:
//     |K[d][mu][nu] - K_unscreened[d][mu][nu]| <= tau r_d,      r_d = ncol[d] (columns with w_i != 0).
// The bound is loose (measured: docs/benchmarks.md). threshold <= 0: no screening.
// Screening is used only where it pays: a density pattern without gaps (compact molecule) or an estimate of the
// remaining work above 0.7 of the full work takes the unscreened path, as does a small system (nbf^2 R naux < 1e9);
// stats() tells. The decision depends on the input only, never on the thread count or on earlier calls.
//
// REPRODUCIBILITY. Bit-identical for every thread count, run to run, and exactly symmetric: every task's boundaries
// follow from the input and buffer_bytes, contributions are added in a fixed order. buffer_bytes, the BLAS and the
// CPU it dispatches on may change the last bits. OpenBLAS / Accelerate: as for the other BLAS-based drivers.
//
// MEMORY. The object: 4 bytes per B row and Q block (B / 512), a row table (24 bytes per row). A call: buffer_bytes for
// Z and 3 ndens nbf^2 doubles for partial sums of K (both kept between calls), 2.25 copies of C, and per thread
// thread_bytes(R): nbf^2 + O(nbf (R + 512)) doubles, R = sum of ncol. No private K per density and thread. bytes() is
// what the object holds now.
//
// NaN / Inf. A non-finite element of C, w or B switches the screening off for the call; the products then
// propagate it by IEEE rules into the elements of K[d] it enters, without an error. Other densities are not affected.
#pragma once

#include <cstddef>
#include <memory>
#include <span>

#include "bite/basis.hpp"
#include "bite/density_fitting.hpp"
#include "bite/drivers.hpp"

namespace bite {

struct RiExchangeOptions {
  int nthreads = 0;          ///< <= 0: the OpenMP default; > max_nthreads: std::invalid_argument
  double threshold = 1e-10;  ///< tau of the header comment, per orbital and element of K; <= 0: no screening; NaN: error
  /// Bytes for the half-transformed integrals Z. Smaller values need more passes over B (each element is still read
  /// the same number of times); at least one pass of 8 auxiliary functions is always held.
  std::size_t buffer_bytes = std::size_t{256} << 20;
  /// ExecOptions::workspace_bytes_max for this driver: a cap on thread_bytes(R) summed over the team (fewer threads
  /// run, same bits; below one thread's need: workspace_limit_error before K is touched). 0: no cap.
  std::size_t workspace_bytes_max = 0;
};

/// What the last RiExchange::exchange() did (diagnostics; deterministic).
struct RiExchangeStats {
  bool screened = false;          ///< the screened path ran
  double half_fraction = 1.0;     ///< floating-point work of the half transform relative to the unscreened path
  double product_fraction = 1.0;  ///< the same for the products Z Z^T
  std::size_t passes = 0;         ///< Q passes
};

class RiExchange {
 public:
  /// B: the output of fit.b_tensor_pairs(orb, pairs, B), or the same layout computed otherwise; NOT copied: it must stay
  /// unchanged as long as the object is used. pairs: j <= i, each pair at most once (std::invalid_argument). Only
  /// naux() and info().ndropped (leading zero columns, skipped) of the fitter are read; the fitter and the basis need not
  /// outlive the constructor. Computes the block norms (one pass over B) if opt.threshold > 0.
  RiExchange(const Basis& orb, const DensityFitter& fit, std::span<const ShellPair> pairs, const double* B,
             const RiExchangeOptions& opt = {});
  ~RiExchange();
  RiExchange(RiExchange&&) noexcept;
  RiExchange& operator=(RiExchange&&) noexcept;

  /// K of ndens densities. C: nbf x R row-major, R = ncol[0] + ... + ncol[ndens - 1], the columns of density 0 first;
  /// w: R weights of any sign, or null (all 1). K: ndens x nbf^2, overwritten. Columns need not be orthogonal: orbitals
  /// (w = null or occupations) or the eigenvectors of a symmetric difference density (w = eigenvalues).
  /// Not const: the object keeps its buffers. One call at a time per object.
  void exchange(std::size_t ndens, const std::size_t* ncol, const double* C, double* K, const double* w = nullptr);

  /// False: every call takes the unscreened path (threshold <= 0, compact basis, NaN / Inf in B).
  bool can_screen() const noexcept;

  /// As exchange(), but only if the screened path runs: true and K, or false and K untouched (the input has nothing to
  /// screen: compact molecule, threshold <= 0, NaN / Inf, no columns). For callers with a K builder of their own for
  /// that case. Without can_screen() a refusal is free, otherwise it
  /// costs the localization and the bounds of three Q blocks.
  bool exchange_if_screened(std::size_t ndens, const std::size_t* ncol, const double* C, double* K,
                            const double* w = nullptr);

  /// Exchange of response densities, for many perturbations p = 0 .. npert - 1 at once, projected on the fixed orbitals:
  ///   V[p * ndens + d] = K[D_pd] C_d  (nbf x ncol[d], overwritten),   D_pd = C_d Y[p]_d^T + Y[p]_d C_d^T
  /// with the exchange matrix K of the header comment, now of two different sets of columns. C: the fixed (occupied)
  /// orbitals of all densities, nbf x R row-major as in exchange(); Y[p]: the same shape, any values (first-order
  /// orbitals). That is what coupled-perturbed equations need: the virtual-occupied block is Cvirt^T V.
  /// No screening, whatever the threshold: the scale of a response is arbitrary, and an iteration needs products that are
  /// linear in Y. C is half-transformed once per call and the B rows are gathered once for several p: pass all
  /// perturbations of an iteration together. Bit-identical for every number of threads; npert may change the last bits.
  /// The blocks V[k] must not overlap each other, C or any Y[p] (std::invalid_argument).
  void exchange_response(std::size_t ndens, const std::size_t* ncol, const double* C, std::size_t npert,
                         const double* const* Y, double* const* V);
  /// Upper bound of the bytes one thread holds during exchange_response() (counted by workspace_bytes_max), without the
  /// packing buffers of the matrix products (BITE_BLAS=NONE: up to 256 x 2048 doubles and a small block more, usually far less; an external BLAS has its own).
  std::size_t response_thread_bytes(std::size_t R) const noexcept;
  /// Bytes of the shared buffer of exchange_response() (kept between calls, as the one of exchange()): at most
  /// buffer_bytes, or 16 (nbf + R) R doubles if that is more. Apart from it and the threads nothing grows with npert.
  std::size_t response_buffer_bytes(std::size_t R, std::size_t npert) const;

  std::size_t nbf() const noexcept;
  const RiExchangeStats& stats() const noexcept;
  /// Bytes one thread holds during exchange() with R columns in total (counted by workspace_bytes_max), without the packing
  /// buffers of the matrix products.
  std::size_t thread_bytes(std::size_t R) const noexcept;
  /// Bytes the object holds now (tables and kept buffers; not B).
  std::size_t bytes() const noexcept;
  /// Frees the buffers kept between calls.
  void release_buffers() noexcept;

  struct Impl;  ///< implementation detail (opaque)

 private:
  std::unique_ptr<Impl> p_;
};

}  // namespace bite
