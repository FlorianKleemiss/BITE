// build_jk's buffer window under stress: many small calls with buffer_bytes of 2 and 3 chunk buffers, so that
// threads wait for the window and fold for each other all the time, at 4, 7 and 16 threads; planar (7 densities,
// 3 of them non-symmetric) and density-interleaved (16 densities) updates, K only and J + K. Every call must finish
// (a watchdog aborts the process after 900 s x BITE_TEST_TIME_SCALE, above ctest TIMEOUT 600; idle run ~65 s) and give the bits of the 1-thread call. (A window
// of one buffer serialises the chunks and is covered by test_numerics_fixes.)
// Regression test of R21 (2026-12-24): a thread that folded the last slice of a chunk just before its own window
// wait did not wake the other waiters, and build_jk hung (methane cc-pVTZ, 7 densities, K only, 2 buffers, 4
// threads: within the first 3 calls).
#include <doctest.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

#include "common/contracted.hpp"
#include "common/molecules.hpp"
#include "common/time_scale.hpp"
#include "bite/bite.hpp"

using namespace bite;

TEST_CASE("build_jk: tiny buffer windows at 4 / 7 / 16 threads never hang and keep the bits") {
  std::atomic<bool> done{false};
  // Watchdog limit: 900 s x BITE_TEST_TIME_SCALE (env, default 1; docs/verification.md), deliberately above the ctest TIMEOUT (600 s) so that on a loaded machine ctest decides; ASan needs ~600 s idle: scale 4 and a larger --timeout.
  const double limit_s = 900.0 * testing::time_scale();
  std::thread watchdog([&] {
    const auto t0 = std::chrono::steady_clock::now();
    while (!done.load()) {
      if (std::chrono::steady_clock::now() - t0 > std::chrono::duration<double>(limit_s)) {
        std::fprintf(stderr, "test_jk_window_stress: build_jk did not finish within %.0f s (hang)\n", limit_s);
        std::fflush(stderr);
        std::abort();
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
  });
  const auto at = testing::methane();
  const Basis orb = testing::load_basis(at, "cc-pvtz");
  const std::size_t n2 = orb.nbf() * orb.nbf();
  for (const std::size_t nd : {std::size_t{7}, std::size_t{16}}) {
    testing::Vec D;
    std::size_t nonsym = 0;
    for (std::size_t d = 0; d < nd; ++d) {
      const bool sym = d % 2 == 0 || d >= 6;  // 3 non-symmetric densities
      nonsym += !sym;
      const testing::Vec x = testing::random_density(orb, 700 + d, sym);
      D.insert(D.end(), x.begin(), x.end());
    }
    for (const bool wantJ : {false, true}) {
      ExecOptions o;
      o.nthreads = 1;
      o.nonsymmetric_k = true;
      const JKResult ref = build_jk(orb, D, wantJ, true, o);
      const std::size_t buf = ((wantJ ? nd : 0) + nd + nonsym) * n2 * sizeof(double);
      // the R21 reproducer's configuration (7 densities, K only) most often, the others a few times
      const int reps = nd == 7 && !wantJ ? 25 : 5;
      for (const std::size_t cap : {2 * buf, 3 * buf}) {
        for (const int nt : {4, 7, 16}) {
          o.nthreads = nt;
          o.buffer_bytes = cap;
          int bad = 0;
          for (int rep = 0; rep < reps; ++rep) {
            const JKResult r = build_jk(orb, D, wantJ, true, o);
            bad += !testing::bit_equal(r.K, ref.K) || (wantJ && !testing::bit_equal(r.J, ref.J));
          }
          INFO("nd " << nd << " J " << wantJ << " cap " << cap << " threads " << nt);
          CHECK(bad == 0);
        }
      }
    }
  }
  done = true;
  watchdog.join();
}
