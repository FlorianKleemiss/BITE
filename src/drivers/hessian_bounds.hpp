// Envelope bounds of first and second centre derivatives of shells, for the rigorous screening of the Hessian
// drivers (internal header; coulomb_3c_hessian, coulomb_4c_hessian; docs/implementation.md part 2, sections 5.5,
// 5.6) and of contract_point_potential_gradient (first_deriv_envelope, point_grad_envelope).
#pragma once

#include <algorithm>
#include <cmath>

#include "bite/basis.hpp"
#include "drivers/screening.hpp"
#include "integrals/deriv_kernels.hpp"
#include "integrals/workspace.hpp"
#include "math/cart2sph.hpp"

namespace bite::drv::hbound {

// max over spherical components m of sum_c |C_l[m][c]| (1 for cartesian): |sph function| <= this * max |cart|
inline double cart2sph_rowsum(int l, Angular ang) {
  if (ang == Angular::Cartesian) return 1.0;
  const double* C = math::cart2sph_matrix(l);
  const int nc = ncart(l);
  double m = 0.0;
  for (int r = 0; r < nsph(l); ++r) {
    double s = 0.0;
    for (int c2 = 0; c2 < nc; ++c2) s += std::fabs(C[r * nc + c2]);
    m = std::max(m, s);
  }
  return m;
}

// Cartesian auxiliary shells of the first and second centre derivatives of a shell (kernel::DerivShell applied
// twice). With f_i = x_A^i e^{-a x_A^2}: d/dA_x f_i = 2a f_{i+1} - i f_{i-1}, hence for a cartesian function
//     d/dA_x       = p_{+x} - i m_{-x}                                     p: l+1, coefficients 2a c; m: l-1, c
//     d2/dA_x dA_x = pp_{+2x} - (2i+1) pm + i(i-1) mm_{-2x}                 pp: l+2, 4a^2 c; pm: l, 2a c; mm: l-2, c
//     d2/dA_x dA_y = pp_{+x+y} - j pm_{+x-y} - i pm_{-x+y} + i j mm_{-x-y}  (x != y)
// and, with i + j <= l, i j <= l^2/4 <= l(l-1) for l >= 2 (i j = 0 for l = 1), every first / second derivative of
// every function is bounded by rs (|p| + l |m|) / rs (|pp| + (2l+1) |pm| + l(l-1) |mm|) componentwise (rs: the
// cart->sph row sum). Every bound used here is linear in the function, so it carries over to Schwarz factors.
struct DerivShells2 {
  ShellView p{}, m{}, pp{}, pm{}, mm{};
  double l1 = 0.0;  ///< weight of m: l (0 for l = 0: m absent)
  double w2 = 0.0;  ///< weight of pm: 2l + 1
  double l2 = 0.0;  ///< weight of mm: l(l-1) (0 for l <= 1: mm absent)
  double rs = 1.0;
};
inline DerivShells2 deriv_shells2(const ShellView& s, Angular ang, kernel::Workspace& ws) {
  DerivShells2 d;
  const kernel::DerivShell d1 = kernel::make_deriv_shell(s, ws);
  const kernel::DerivShell dp = kernel::make_deriv_shell(d1.plus, ws);
  d.p = d1.plus;
  d.pp = dp.plus;
  d.pm = dp.minus;  // l, coefficients 2a c (plus.l >= 1)
  d.w2 = 2.0 * s.l + 1.0;
  if (d1.has_minus) {
    d.m = d1.minus;
    d.l1 = static_cast<double>(s.l);
    if (s.l >= 2) {
      d.mm = kernel::make_deriv_shell(d1.minus, ws).minus;  // l-2, coefficients c
      d.l2 = static_cast<double>(s.l) * (s.l - 1.0);
    }
  }
  d.rs = cart2sph_rowsum(s.l, ang);
  return d;
}

// envelopes of DerivShells2 (orbital shells)
struct DerivEnv2 {
  drv::Envelope p, m, pp, pm, mm;
  double l1 = 0.0, w2 = 0.0, l2 = 0.0, rs = 1.0;
};
inline DerivEnv2 deriv_env2(const ShellView& s, Angular ang, kernel::Workspace& ws) {
  kernel::Workspace::Scope sc(ws);
  const DerivShells2 d = deriv_shells2(s, ang, ws);
  DerivEnv2 e;
  e.p = drv::shell_envelope(d.p, Angular::Cartesian);
  e.pp = drv::shell_envelope(d.pp, Angular::Cartesian);
  e.pm = drv::shell_envelope(d.pm, Angular::Cartesian);
  if (d.l1 > 0.0) e.m = drv::shell_envelope(d.m, Angular::Cartesian);
  if (d.l2 > 0.0) e.mm = drv::shell_envelope(d.mm, Angular::Cartesian);
  e.l1 = d.l1;
  e.w2 = d.w2;
  e.l2 = d.l2;
  e.rs = d.rs;
  return e;
}

inline double env_schwarz(const drv::Envelope& a, const drv::Envelope& b) {
  return drv::schwarz_envelope(drv::pair_envelope(a, b));
}

// One Gaussian envelope of the first centre derivative of every function of a shell, in every direction:
//     |d/dA_x f(r)| <= rs (M+ e^{-a+ |r-A|^2} + l M- e^{-a- |r-A|^2}) <= M' e^{-a' |r-A|^2},
//     M' = rs (M+ + l M-),  a' = min(a+, a-)
// (p / m: the cartesian l+1 / l-1 shells of kernel::DerivShell, d/dA_x cart = p_{+x} - i m_{-x} with i <= l;
// e^{-a r^2} <= e^{-a' r^2} for a' <= a). Used by the point-potential gradient screening, where one envelope per
// differentiated shell keeps the per-point test at one distance per term.
inline drv::Envelope first_deriv_envelope(const ShellView& s, Angular ang, kernel::Workspace& ws) {
  kernel::Workspace::Scope sc(ws);
  const kernel::DerivShell d = kernel::make_deriv_shell(s, ws);
  drv::Envelope e = drv::shell_envelope(d.plus, Angular::Cartesian);
  double M = e.M;
  if (d.has_minus) {
    const drv::Envelope m = drv::shell_envelope(d.minus, Angular::Cartesian);
    M += static_cast<double>(s.l) * m.M;
    if (m.M != 0.0) e.alpha = std::min(e.alpha, m.alpha);
  }
  e.M = cart2sph_rowsum(s.l, ang) * M;
  e.l = s.l;
  for (int k = 0; k < 3; ++k) e.C[k] = s.center[k];
  return e;
}

// Point-potential gradient bound of a shell pair (a, b): with the pair envelopes
//     da = pair_envelope(first_deriv_envelope(a), envelope(b)),  db = pair_envelope(envelope(a), first_deriv_envelope(b))
// and 0 <= w(r) <= 1/r (1/r, erf, erfc), every centre derivative of (mu nu | w(|r - r_g|)), mu in a, nu in b,
// satisfies (as the value bound of bite/point_potential.hpp, the potential of a positive Gaussian charge is at most
// its total charge times min(2 sqrt(p/pi), 1/distance))
//     |d/dA_x (mu nu|w_g)| <= da.S min(2 sqrt(da.p/pi), 1/|da.P - r_g|),  |d/dB_x (mu nu|w_g)| <= the same with db,
// and the point derivative (= -(d/dA + d/dB), translational invariance) by the sum of the two.
struct PointGradEnvelope {
  drv::PairEnvelope da, db;
  double capa = 0.0, capb = 0.0;  ///< da.S 2 sqrt(da.p/pi), db.S 2 sqrt(db.p/pi): the bounds at distance 0
};
inline PointGradEnvelope point_grad_envelope(const drv::Envelope& a, const drv::Envelope& da, const drv::Envelope& b,
                                             const drv::Envelope& db) {
  constexpr double kPi = 3.14159265358979323846;
  PointGradEnvelope e;
  e.da = drv::pair_envelope(da, b);
  e.db = drv::pair_envelope(a, db);
  e.capa = e.da.S * 2.0 * std::sqrt(e.da.p / kPi);
  e.capb = e.db.S * 2.0 * std::sqrt(e.db.p / kPi);
  return e;
}
/// max over the A and B derivative bounds of point_grad_envelope at point r (one bound for all six components).
inline double point_grad_bound(const PointGradEnvelope& e, const double* r) {
  auto one = [&](const drv::PairEnvelope& p, double cap) {
    const double dx = p.P[0] - r[0], dy = p.P[1] - r[1], dz = p.P[2] - r[2];
    const double d = std::sqrt(dx * dx + dy * dy + dz * dz);
    return d * cap > p.S ? p.S / d : cap;
  };
  return std::max(one(e.da, e.capa), one(e.db, e.capb));
}

}  // namespace bite::drv::hbound
