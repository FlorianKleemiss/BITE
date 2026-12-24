// Run-time choice between the baseline kernels and their AVX2 + FMA copies (core/isa.hpp). Compiled with the build's
// own flags: in a portable build this file is baseline code like everything outside the copies.
#include "core/isa.hpp"

#include <atomic>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>

#include "core/cpu_features.h"

namespace bite::isa {

namespace {
std::atomic<int> g_mode{-1};  // test hook: -1 automatic, 0 baseline, 1 AVX2 copies

#if BITE_ISA_DISPATCH
int cpu_avx2() noexcept {
  // bite_cpu_missing_isa: CPUID and XGETBV (AVX2 and FMA count only if the OS saves the ymm state)
  static const int has = [] {
    unsigned char req[BITE_ISA_COUNT] = {}, miss[BITE_ISA_COUNT];
    req[BITE_ISA_AVX] = req[BITE_ISA_AVX2] = req[BITE_ISA_FMA] = 1;
    return bite_cpu_missing_isa(req, miss) == 0 ? 1 : 0;
  }();
  return has;
}
int env_baseline() noexcept {
  static const int v = [] {
    const char* e = std::getenv("BITE_ISA");
    const int r = parse_env(e);
    if (r < 0)  // a typo must not silently run the other kernel set: say so once, take the baseline
      std::fprintf(stderr,
                   "BITE: unknown BITE_ISA value \"%s\" (expected auto, avx2, baseline or sse2); using the "
                   "baseline kernels\n",
                   e);
    return r == 0 ? 0 : 1;
  }();
  return v;
}
#endif
}  // namespace

int parse_env(const char* value) noexcept {
  if (value == nullptr) return 0;
  while (std::isspace(static_cast<unsigned char>(*value))) ++value;
  std::size_t n = std::strlen(value);
  while (n > 0 && std::isspace(static_cast<unsigned char>(value[n - 1]))) --n;
  if (n == 0) return 0;
  char low[16];
  if (n >= sizeof low) return -1;
  for (std::size_t i = 0; i < n; ++i) low[i] = char(std::tolower(static_cast<unsigned char>(value[i])));
  low[n] = '\0';
  for (const char* a : {"auto", "avx2", "1", "on"})
    if (std::strcmp(low, a) == 0) return 0;
  for (const char* b : {"baseline", "sse2", "0", "off"})
    if (std::strcmp(low, b) == 0) return 1;
  return -1;
}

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
