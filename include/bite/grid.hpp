// bite - basis-function values and derivatives on grid points (for numerical integration, DFT).
//
//   ao_values(basis, npts, points, deriv, out)            all basis functions
//   ao_values(basis, shells, npts, points, deriv, out)    only the listed shells, compact columns
//   ao_shell_radii(basis, threshold)                      cutoff radius per shell
//
// OUTPUT LAYOUT. out[comp][point][bf], row-major: ao_ncomp(deriv) * npts * nbf doubles, completely
// overwritten. Every component is an (npts x nbf) row-major matrix. Components:
//   deriv 0:  chi                                   (1)
//   deriv 1:  chi | d/dx d/dy d/dz                  (4)
//   deriv 2:  ... | dxx dxy dxz dyy dyz dzz         (10)
//   deriv 3:  ... | dxxx dxxy dxxz dxyy dxyz dxzz dyyy dyyz dyzz dzzz   (20)
//   deriv 4:  ... | dxxxx dxxxy dxxxz dxxyy dxxyz dxxzz dxyyy dxyyz dxyzz dxzzz
//                   dyyyy dyyyz dyyzz dyzzz dzzzz                       (35)
// Derivatives are with respect to the grid point r (the electron coordinate), NOT the centre; the
// centre derivative is the negative. The Laplacian is dxx + dyy + dzz.
// Each order appends its unique components (i <= j <= k <= l, lexicographic: x before y before z) after those of
// the lower orders, so the output of order d is a prefix of that of order d + 1, bit for bit (components do not
// depend on the order requested). Equivalently, the components of order n are those with nx + ny + nz = n
// derivatives along x, y, z, nx descending, then ny descending (the cartesian order of a shell with l = n);
// ao_comp(nx, ny, nz) gives the index. This is the component order of pyscf eval_gto (deriv 3 and 4).
// Order 3 (third derivatives, for GGA XC Hessians) gives the gradient of the Laplacian as d/dx lap = dxxx + dxyy +
// dxzz etc. Order 4 (fourth derivatives, for analytic Hessians of Laplacian meta-GGAs) gives the second derivatives
// of the Laplacian as d/dx d/dy lap = dxxxy + dxyyy + dxyzz etc. (6 sums of 3 components); all 15 components are
// written because a reduced grad-grad-Laplacian set would need nearly all cartesian fourth derivatives of the
// angular part anyway and would save only output (26 instead of 35 components).
//
// Basis functions, their order and normalisation are exactly those of the integral drivers
// (bite/basis.hpp): chi_mu(r) such that overlap(basis)[mu][nu] = int chi_mu chi_nu d^3r.
// With a shell list, column = running sum of nfunc over the list in list order (ao_nbf(basis, shells)
// columns); inside a shell the order is the usual one (contraction slow, angular component fast).
//
// THREADS. The functions are serial and re-entrant: call them from your own parallel region, one
// call per grid block. No shared mutable state; no allocation per call (two per-thread buffers grow
// to their largest size once per thread and are freed by bite::release_memory(); the larger holds one
// batch of 4 points (AVX2): 32 * ao_ncomp(deriv) * nbf bytes, 138 KB at deriv 2, 276 KB at deriv 3 and 484 KB at
// deriv 4 with 432 functions). deriv 4 with l > 6 keeps about 100 KB of stack per call (angular part).
#pragma once

#include <array>
#include <cstddef>
#include <span>
#include <vector>

#include "bite/basis.hpp"

namespace bite {

/// Number of components written for derivative order deriv (0, 1, 2, 3, 4): 1, 4, 10, 20, 35.
constexpr int ao_ncomp(int deriv) {
  return deriv == 0 ? 1 : deriv == 1 ? 4 : deriv == 2 ? 10 : deriv == 3 ? 20 : 35;
}

/// Output component of the derivative d^(nx+ny+nz) / dx^nx dy^ny dz^nz (nx, ny, nz >= 0, sum at most 4), e.g.
/// ao_comp(0, 0, 0) = 0, ao_comp(1, 0, 0) = 1, ao_comp(0, 1, 1) = 8, ao_comp(2, 1, 1) = 24.
constexpr int ao_comp(int nx, int ny, int nz) {
  const int n = nx + ny + nz;
  return (n == 0 ? 0 : ao_ncomp(n - 1)) + (n - nx) * (n - nx + 1) / 2 + nz;
}

/// Number of basis functions of a shell list (the column count of the subset form).
std::size_t ao_nbf(const Basis& basis, std::span<const std::size_t> shells);

/// points: 3 * npts doubles (x y z per point, bohr). out: ao_ncomp(deriv) * npts * basis.nbf().
/// Throws std::invalid_argument for deriv outside 0..4.
void ao_values(const Basis& basis, std::size_t npts, const double* points, int deriv, double* out);

/// Only the listed shells (indices into basis, any order, repeats allowed).
/// out: ao_ncomp(deriv) * npts * ao_nbf(basis, shells). Throws std::out_of_range for a bad index.
void ao_values(const Basis& basis, std::span<const std::size_t> shells, std::size_t npts, const double* points,
               int deriv, double* out);

/// Radius R_i per shell such that |d^alpha chi(r)| < threshold for every function of shell i, every derivative
/// of order <= deriv (0 to 4, the same orders as ao_values) at every point with |r - centre_i| > R_i
/// (rigorous bound: r^l sum_p max_k |c_kp| exp(-a_p r^2) times the largest angular factor for the value, and
/// the Leibniz / Hermite bound derived at ao_shell_radii in src/core/ao_grid.cpp for the derivatives). With
/// deriv = 0 only the VALUE is bounded, as before: derivatives decay with the same Gaussians but carry factors
/// of a and r, so pass the order you evaluate. A shell that is below threshold everywhere gets radius 0.
/// Throws std::invalid_argument for deriv outside 0..4.
std::vector<double> ao_shell_radii(const Basis& basis, double threshold, int deriv = 0);

/// Shells whose cutoff spheres intersect the bounding box of the block, in basis order.
/// radii has one nonnegative value in bohr per shell, as returned by ao_shell_radii. An infinite
/// radius keeps that shell. points contains finite xyz triples in bohr. An empty block selects
/// no shells. Throws std::invalid_argument for a wrong length, nonfinite point, negative radius or NaN radius.
[[nodiscard]] std::vector<std::size_t> ao_shells_in_block(const Basis& basis, std::span<const double> radii,
                                                         std::span<const double> points);

/// Precomputed Gaussian envelopes for screening shell pairs in a grid block.
/// The object owns its data and can be shared between threads.
class AOShellPairBounds {
 public:
  explicit AOShellPairBounds(const Basis& basis);

  /// Number of packed lower-triangular shell pairs.
  std::size_t size() const noexcept { return pairs_.size(); }

  /// Bound max |chi_mu(r) chi_nu(r)| over the block and all functions of each shell pair.
  /// Points are finite x, y, z triples in bohr. Bounds are written in (0,0), (1,0), (1,1), ... order.
  /// The enclosing box is also bounded, up to floating-point rounding. An empty block writes zeros.
  /// An infinite bound means the pair must be kept. No allocation is needed during evaluation.
  /// Throws std::invalid_argument for a partial point, nonfinite point, or wrong output size.
  void evaluate(std::span<const double> points, std::span<double> bounds) const;

 private:
  struct Pair {
    std::array<double, 3> center;
    double root_exponent;
    double log_weight;
  };
  std::vector<Pair> pairs_;
};

}  // namespace bite
