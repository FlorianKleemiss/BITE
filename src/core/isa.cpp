// Run-time choice between the baseline kernels and their AVX2 + FMA copies (core/isa.hpp). Compiled with the build's
// own flags: in a portable build this file is baseline code like everything outside the copies.
#include "core/isa.hpp"

#include <atomic>
#include <cstdlib>
#include <cstring>

#include "core/cpu_features.h"

namespace bite::isa {

namespace {
std::atomic<int> g_mode{-1};  // test hook: -1 automatic, 0 baseline, 1 AVX2 copies

#if BITE_ISA_DISPATCH
int cpu_avx2() noexcept {
  // bite_cpu_missing_features: CPUID leaves 1 / 7 and XGETBV (AVX2 and FMA count only if the OS saves the ymm state)
  static const int has = bite_cpu_missing_features(BITE_CPU_AVX | BITE_CPU_AVX2 | BITE_CPU_FMA) == 0 ? 1 : 0;
  return has;
}
int env_baseline() noexcept {
  static const int v = [] {
    const char* e = std::getenv("BITE_ISA");
    return e != nullptr && std::strcmp(e, "baseline") == 0 ? 1 : 0;
  }();
  return v;
}
#endif
}  // namespace

#if BITE_ISA_DISPATCH
std::atomic<int> g_avx2{-1};

int decide_avx2() noexcept {
  const int mode = g_mode.load(std::memory_order_relaxed);
  int v = cpu_avx2();
  if (mode == 0 || (mode < 0 && env_baseline())) v = 0;
  g_avx2.store(v, std::memory_order_relaxed);  // the same value from every thread that races here
  return v;
}
#endif

bool avx2_compiled() noexcept { return BITE_ISA_DISPATCH != 0; }

int active() noexcept {
#if BITE_ISA_DISPATCH
  return avx2() ? 1 : 0;
#else
  return 0;
#endif
}

int set_mode(int mode) noexcept {
  g_mode.store(mode < 0 ? -1 : (mode > 0 ? 1 : 0), std::memory_order_relaxed);
#if BITE_ISA_DISPATCH
  g_avx2.store(-1, std::memory_order_relaxed);  // decided again at the next kernel call
#endif
  return active();
}

}  // namespace bite::isa
