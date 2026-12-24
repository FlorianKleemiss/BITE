// The per-density J / K update of one shell quartet, shared by build_jk (jk_direct.cpp) and coulomb_4c_deriv_jk
// (jk_deriv_atoms.cpp), and its all-densities form for build_jk with many densities; internal header. Formulas:
// jk_direct.cpp, head comment.
#pragma once

#include <array>
#include <cstddef>
#include <utility>

namespace bite::drv::ctr {

using std::size_t;

/// Where one density's quartet update reads and writes: n x n planes, row length n, shell offsets and dims.
struct UpdateArgs {
  size_t n, di, dj, dk, dl, oi, oj, ok, ol;
  const double* v;  // the degeneracy-scaled block (ab|cd), di x dj x dk x dl
  const double* D;  // density plane
  double* Ja;       // J plane of the chunk buffer, nullptr: no J for this density
  double* Ka;       // K plane of the chunk buffer, nullptr: no K
};

/// Adds one quartet's J / K contributions for one density plane (formulas in the head comment). DK / DL > 0 fix
/// the ket dims at compile time (0: run-time u.dk / u.dl). The operations and their order are the same for
/// every instantiation, so the results are bit-identical to the run-time form.
template <size_t DK, size_t DL>
void quartet_update(const UpdateArgs& u) {
  const size_t n = u.n, di = u.di, dj = u.dj, dk = DK ? DK : u.dk, dl = DL ? DL : u.dl, skl = dk * dl;
  const size_t oi = u.oi, oj = u.oj, ok = u.ok, ol = u.ol;
  const double* Dd = u.D;
  double* Ja = u.Ja;
  double* Ka = u.Ka;
  for (size_t a = 0; a < di; ++a) {
    const size_t ia = oi + a;
    for (size_t b = 0; b < dj; ++b) {
      const size_t ib = oj + b;
      const double* vab = u.v + (a * dj + b) * skl;
      if (Ja) {
        const double dab = Dd[ia * n + ib];
        double s = 0.0;
        for (size_t cc = 0; cc < dk; ++cc) {
          const double* vr = vab + cc * dl;
          const double* Dr = Dd + (ok + cc) * n + ol;
          double* Jr = Ja + (ok + cc) * n + ol;
          for (size_t dd = 0; dd < dl; ++dd) {
            s += vr[dd] * Dr[dd];
            Jr[dd] += vr[dd] * dab;
          }
        }
        Ja[ia * n + ib] += s;
      }
      if (Ka) {
        const double* Da = Dd + ia * n;  // row a
        const double* Db = Dd + ib * n;  // row b
        double* Kra = Ka + ia * n;
        double* Krb = Ka + ib * n;
        for (size_t cc = 0; cc < dk; ++cc) {
          const size_t kc = ok + cc;
          const double* vr = vab + cc * dl;
          const double dac = Da[kc], dbc = Db[kc];
          double sac = 0.0, sbc = 0.0;
          for (size_t dd = 0; dd < dl; ++dd) {
            const double x = vr[dd];
            sac += x * Db[ol + dd];   // K[a][c] += (ab|cd) D[b][d]
            sbc += x * Da[ol + dd];   // K[b][c] += (ab|cd) D[a][d]
            Krb[ol + dd] += x * dac;  // K[b][d] += (ab|cd) D[a][c]
            Kra[ol + dd] += x * dbc;  // K[a][d] += (ab|cd) D[b][c]
          }
          Kra[kc] += sac;
          Krb[kc] += sbc;
        }
      }
    }
  }
}

/// The same update for all densities of a call at once, in the density-interleaved layout: element (r, c) of
/// density d is at [(r n + c) nd + d] (u.D: stride ndk, the first nd entries symmetric, the rest antisymmetric
/// parts that only K sees; u.Ja: stride nd; u.Ka: stride ndk). tmp: 2 ndk doubles. For every density the
/// operations on every element and their order are exactly those of quartet_update (the density loop is the
/// innermost one, and where two pointers can coincide -- a == b in a diagonal bra shell, or a J element of the
/// ket that is the bra element -- the two updates stay in separate loops in quartet_update's order), so each
/// density's result is bit-identical to the planar form; the density loop is contiguous and vectorises.
inline void quartet_update_multi(const UpdateArgs& u, size_t nd, size_t ndk, double* tmp) {
  const size_t n = u.n, di = u.di, dj = u.dj, dk = u.dk, dl = u.dl, skl = dk * dl;
  const size_t oi = u.oi, oj = u.oj, ok = u.ok, ol = u.ol;
  const double* Dd = u.D;
  double* Ja = u.Ja;
  double* Ka = u.Ka;
  double* const s0 = tmp;
  double* const s1 = tmp + ndk;
  for (size_t a = 0; a < di; ++a) {
    const size_t ia = oi + a;
    for (size_t b = 0; b < dj; ++b) {
      const size_t ib = oj + b;
      const double* vab = u.v + (a * dj + b) * skl;
      if (Ja) {
        const double* dab = Dd + (ia * n + ib) * ndk;
        for (size_t d = 0; d < nd; ++d) s0[d] = 0.0;
        for (size_t cc = 0; cc < dk; ++cc)
          for (size_t dd = 0; dd < dl; ++dd) {
            const double x = vab[cc * dl + dd];
            const size_t e = (ok + cc) * n + ol + dd;
            const double* Dr = Dd + e * ndk;
            double* Jr = Ja + e * nd;
            for (size_t d = 0; d < nd; ++d) {
              s0[d] += x * Dr[d];
              Jr[d] += x * dab[d];
            }
          }
        double* Jab = Ja + (ia * n + ib) * nd;
        for (size_t d = 0; d < nd; ++d) Jab[d] += s0[d];
      }
      if (Ka) {
        for (size_t cc = 0; cc < dk; ++cc) {
          const size_t kc = ok + cc;
          const double* dac = Dd + (ia * n + kc) * ndk;
          const double* dbc = Dd + (ib * n + kc) * ndk;
          for (size_t d = 0; d < ndk; ++d) s0[d] = 0.0, s1[d] = 0.0;
          for (size_t dd = 0; dd < dl; ++dd) {
            const double x = vab[cc * dl + dd];
            const double* Dbd = Dd + (ib * n + ol + dd) * ndk;
            const double* Dad = Dd + (ia * n + ol + dd) * ndk;
            double* Kbd = Ka + (ib * n + ol + dd) * ndk;
            double* Kad = Ka + (ia * n + ol + dd) * ndk;
            for (size_t d = 0; d < ndk; ++d) {
              s0[d] += x * Dbd[d];   // K[a][c] += (ab|cd) D[b][d]
              s1[d] += x * Dad[d];   // K[b][c] += (ab|cd) D[a][d]
              Kbd[d] += x * dac[d];  // K[b][d] += (ab|cd) D[a][c]
            }
            for (size_t d = 0; d < ndk; ++d) Kad[d] += x * dbc[d];  // K[a][d] += (ab|cd) D[b][c] (Kad == Kbd if a == b)
          }
          double* Kac = Ka + (ia * n + kc) * ndk;
          double* Kbc = Ka + (ib * n + kc) * ndk;
          for (size_t d = 0; d < ndk; ++d) Kac[d] += s0[d];
          for (size_t d = 0; d < ndk; ++d) Kbc[d] += s1[d];
        }
      }
    }
  }
}

// Ket dims fixed at compile time for s, p, spherical d and cartesian d (1, 3, 5, 6). With run-time trip counts
// the inner loops of one to six iterations were dominated by loop overhead and mispredicted exits (synthetic
// water18-like quartets, AKL007 head node 2026-12-10: 6.6 -> 3.8 ns per integral; fixing di / dj as well gave
// only 3.7). Other dims take the run-time form.
using UpdateFn = void (*)(const UpdateArgs&);
inline constexpr size_t kFixedDims[4] = {1, 3, 5, 6};
template <size_t C>
constexpr UpdateFn fixed_update() {
  return &quartet_update<kFixedDims[C / 4], kFixedDims[C % 4]>;
}
template <size_t... C>
constexpr std::array<UpdateFn, sizeof...(C)> fixed_updates(std::index_sequence<C...>) {
  return {fixed_update<C>()...};
}
inline constexpr std::array<UpdateFn, 16> kFixedUpdates = fixed_updates(std::make_index_sequence<16>{});

inline int fixed_dim_index(size_t d) {
  for (int i = 0; i < 4; ++i)
    if (kFixedDims[i] == d) return i;
  return -1;
}

inline UpdateFn update_for(size_t dk, size_t dl) {
  const int k = fixed_dim_index(dk), l = fixed_dim_index(dl);
  return k < 0 || l < 0 ? &quartet_update<0, 0> : kFixedUpdates[static_cast<size_t>(k * 4 + l)];
}

}  // namespace bite::drv::ctr
