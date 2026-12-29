// bite - direct (integral-direct) Coulomb and exchange matrices from four-centre integrals.
//
//   J[d][mu][nu] = sum_{la si} (mu nu|la si) D[d][la][si]
//   K[d][mu][nu] = sum_{la si} (mu la|nu si) D[d][la][si]
// for d < ndens symmetric densities (row-major nbf x nbf, stored one after another). The operator is
// that of ExecOptions::omega (0: 1/r; > 0: erf(w r)/r, long-range; < 0: erfc(|w| r)/r, short-range),
// so range-separated exchange is build_jk(orb, D, nullptr, K, {.omega = w}). No integral is stored.
//
// NON-SYMMETRIC D: the routines use (D + D^T)/2 (J depends only on it anyway; for K this is a
// definition). J and K are exactly symmetric (mirror elements bit-identical).
// With ExecOptions::nonsymmetric_k = true K is built from D as passed instead (response and trial densities):
// K[D] = K[(D+D^T)/2] + K[(D-D^T)/2], the second part being exactly antisymmetric.
//
// ALGORITHM. Unique shell quartets (ab|cd), ab >= cd (8-fold permutational symmetry), each computed once
// by the four-centre kernel from shell-pair data built once per call; every quartet updates the J/K
// blocks of all of its symmetric images with the degeneracy factor. A quartet that only J needs (J alone; with
// J and K and screening on: Q_ab Q_cd min(1, max(|D_ac|,|D_ad|,|D_bc|,|D_bd|)) < threshold) takes the J-engine
// path only for a single density (ndens = 1; with more densities the AO path is faster) whose Hermite densities
// fit in 512 MiB, and with J and K only if such quartets carry at least 30 % of the estimated work: a decision from
// the basis, densities and threshold alone, never from the thread count. Of these quartets the ones with two segmented
// spherical pairs of L <= 2 are computed in ket batches with a J update alone instead (faster for them, the same
// screening; K does not receive them). The J-engine forms no AO integral block,
// only the Coulomb interaction of the pairs' Hermite densities (McMurchie-Davidson; per pair built once per call,
// 8 sum_pairs nprim_pair nherm bytes, e.g. <= 16 MiB for polyglycine-15 def2-SVP, 1089 functions; counted in
// workspace_bytes(Workload::BuildJK) once, not per thread). J equals the full path's to rounding (measured <= 6e-15
// relative to max|J| for molecules, 1.3e-14 for random bases with cancelling contractions).
//
// SCREENING (ExecOptions::screening; Estimate treated as Rigorous). A quartet is skipped if
//     Q_ab Q_cd < threshold                          (rigorous Schwarz, as coulomb_4c)
//  or Q_ab Q_cd * w < threshold,  w = max( max|D_ab|, max|D_cd| [J],  max|D_ac|,|D_ad|,|D_bc|,|D_bd| [K] )
// (block maxima over all densities; only the requested matrices enter w). Each skipped quartet changes an
// element of J or K by at most nfunc^2 * threshold * max(1, max|D|). Default threshold 1e-14; measured
// deviation from the unscreened build (screening plus the rounding of the other summation order) up to
// 2.2e-14 relative to max|J|, max|K| (def2-SVP core densities of decane, water18, eicosane, 2026-12-10); at
// 1e-12 / 1e-9 the absolute error is <= 8e-13 / 8e-10 (tests/ref/test_contracted_jk.cpp, water dimer 10 A apart).
// Screening::off() computes every unique quartet. With J and K requested and the J-engine in use (above), K receives
// exactly the quartets whose K weight passes (since 2026-12-25; before, also those kept only for J), so K of such a
// J + K call equals that of a K-only call up to rounding (the chunk boundaries differ).
//
// REPRODUCIBILITY. Quartets are split into chunks independent of the thread count; every chunk
// accumulates into its own buffer and the buffers are folded in chunk order (the number of buffers alive
// at a time is capped by ExecOptions::buffer_bytes): J and K are BIT-IDENTICAL for every thread count.
//
// MANY DENSITIES (e.g. the right-hand sides of a response / CPHF solver): pass them in ONE call. Each quartet is
// computed once for all of them (and from 14 density planes on applied by one vectorised loop over the densities),
// so a call with nd densities costs far less than nd calls (heptane def2-SVP, J + K, 16 threads: nd = 69 in about
// 0.071 of the time of 69 single calls; docs/benchmarks.md 2026-12-24). The weights are block maxima over all
// densities, so each density's J, K differ from its single call at the rounding / screening level only; the chunk
// buffers grow with nd (buffer_bytes caps how many exist).
#pragma once

#include <cstddef>
#include <span>
#include <vector>

#include "bite/basis.hpp"
#include "bite/drivers.hpp"

namespace bite {

/// J and/or K for ndens densities (D: ndens * nbf^2 doubles). J or K may be null (not computed); each
/// non-null output receives ndens * nbf^2 doubles (overwritten).
void build_jk(const Basis& orb, std::size_t ndens, const double* D, double* J, double* K, const ExecOptions& opt = {});

struct JKResult {
  std::vector<double> J, K;  ///< empty if not requested
};
/// ndens = D.size() / nbf^2 (must divide exactly).
JKResult build_jk(const Basis& orb, std::span<const double> D, bool want_j = true, bool want_k = true,
                  const ExecOptions& opt = {});

}  // namespace bite
