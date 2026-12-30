// StoredJK's state (bite/stored_jk.hpp, drivers/stored_jk.cpp; internal header). Shared by the baseline object of
// stored_jk.cpp and its AVX2 + FMA copy (core/isa.hpp): the copy's wrapper includes this header before its target
// region, so the inline members below are baseline code in both objects.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <utility>
#include <vector>

#include "bite/stored_jk.hpp"
#include "core/isa.hpp"
#include "drivers/contracted_detail.hpp"

namespace bite {

struct StoredJK::Impl {
  Basis basis;
  double omega = 0.0, tau_b = 0.0;
  std::vector<std::uint32_t> image;     // symmetry: ShellSymmetry::image (order * nshell), empty without
  std::vector<drv::ctr::PairIJ> pairs;  // kept shell pairs, decreasing Q
  std::vector<double> q;                // their Schwarz factors
  std::vector<std::uint64_t> nq;        // stored kets of bra row p: 0 .. nq[p]-1
  std::vector<std::uint64_t> rowoff;    // np + 1, offset of row p in val
  std::vector<std::uint64_t> cum;       // np + 1, prefix sums of f_p
  std::unique_ptr<double[]> val;        // nval doubles (null when streaming)
  std::uint64_t nval = 0;
  // streaming: values at byte val_off of `file`, at most buffer_bytes of them in memory per contract
  std::filesystem::path file;
  std::uint64_t val_off = 0;
  std::size_t buffer_bytes = 0;
  mutable std::atomic<std::size_t> held{0}, peak{0};  // stored-value bytes in memory during contract

  explicit Impl(const Basis& b) : basis(b) {}

  std::size_t block(std::size_t p, std::size_t q) const { return (cum[p + 1] - cum[p]) * (cum[q + 1] - cum[q]); }
  std::size_t max_block() const {
    std::vector<std::uint64_t> pm(pairs.size() + 1, 0);  // pm[k] = max f_q over q < k (stored kets: a prefix)
    for (std::size_t k = 0; k < pairs.size(); ++k) pm[k + 1] = std::max<std::uint64_t>(pm[k], cum[k + 1] - cum[k]);
    std::size_t b = 0;
    for (std::size_t p = 0; p < pairs.size(); ++p) b = std::max<std::size_t>(b, (cum[p + 1] - cum[p]) * pm[nq[p]]);
    return b;
  }
  /// Whole blocks from (p, q) on in file order, before row pe, together at most cap doubles; advances
  /// (p, q) past them and returns their doubles. `out` (if given) receives the blocks.
  std::uint64_t take_blocks(std::size_t& p, std::size_t& q, std::size_t pe, std::uint64_t cap,
                       std::vector<std::pair<std::size_t, std::size_t>>* out = nullptr) const {
    std::uint64_t n = 0;
    while (p < pe) {
      if (q >= nq[p]) {
        ++p;
        q = 0;
        continue;
      }
      const std::uint64_t b = block(p, q);
      if (n + b > cap) break;
      if (out) out->push_back({p, q});
      n += b;
      ++q;
    }
    return n;
  }

  /// cum, rowoff and nval from pairs and nq
  void finish(const drv::ctr::Shells& O) {
    const std::size_t np = pairs.size();
    cum.assign(np + 1, 0);
    rowoff.assign(np + 1, 0);
    for (std::size_t p = 0; p < np; ++p) cum[p + 1] = cum[p] + O.dim[pairs[p].i] * O.dim[pairs[p].j];
    for (std::size_t p = 0; p < np; ++p) rowoff[p + 1] = rowoff[p] + (cum[p + 1] - cum[p]) * cum[nq[p]];
    nval = rowoff[np];
  }
  static std::size_t index_bytes(std::size_t np) {
    return np * (sizeof(drv::ctr::PairIJ) + sizeof(double) + sizeof(std::uint64_t)) +
           2 * (np + 1) * sizeof(std::uint64_t);
  }
  std::size_t bytes() const {
    return index_bytes(pairs.size()) + (file.empty() ? static_cast<std::size_t>(nval) * sizeof(double) : 0);
  }
};

namespace drv::sjk {
BITE_ISA_BEGIN  // AVX2 + FMA copy in the inline namespace avx2 (core/isa.hpp)
/// StoredJK::contract after its option check: J / K of ndens densities from the stored integrals of m.
void contract(const StoredJK::Impl& m, std::size_t ndens, const double* D, double* J, double* K,
              const ExecOptions& opt);
BITE_ISA_END
}  // namespace drv::sjk

}  // namespace bite
