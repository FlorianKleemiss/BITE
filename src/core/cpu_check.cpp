// The run-time CPU-feature check. CMake compiles THIS file without AVX/AVX2/FMA/BMI/F16C (see CMakeLists.txt), whatever
// the rest of the build targets, so it can run on a CPU that lacks them. Keep it free of anything that could inline
// vector code (no <algorithm> loops over data, no BLAS).
#include "core/cpu_check.hpp"

#include <string>

namespace bite::detail {

std::atomic<unsigned> g_cpu_verified{0};
namespace {
std::atomic<unsigned> g_present_mask{~0u};  // test hook: features reported as present
}

unsigned detect_cpu_features() noexcept {
  unsigned f = 0;
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
  __builtin_cpu_init();
  // __builtin_cpu_supports includes the OS check (XGETBV) for the AVX state
  if (__builtin_cpu_supports("avx")) f |= kCpuAvx;
  if (__builtin_cpu_supports("avx2")) f |= kCpuAvx2;
  if (__builtin_cpu_supports("fma")) f |= kCpuFma;
  if (__builtin_cpu_supports("bmi")) f |= kCpuBmi;
  if (__builtin_cpu_supports("bmi2")) f |= kCpuBmi2;
  if (__builtin_cpu_supports("f16c")) f |= kCpuF16c;
#else
  f = ~0u;  // not x86 (or an unknown compiler): nothing was compiled in that could be checked
#endif
  return f & g_present_mask.load(std::memory_order_relaxed);
}

const char* cpu_feature_names(unsigned mask) {
  static thread_local std::string s;
  s.clear();
  const struct { unsigned bit; const char* name; } t[] = {{kCpuAvx, "AVX"}, {kCpuAvx2, "AVX2"}, {kCpuFma, "FMA"},
                                                           {kCpuBmi, "BMI"}, {kCpuBmi2, "BMI2"}, {kCpuF16c, "F16C"}};
  for (const auto& e : t)
    if (mask & e.bit) {
      if (!s.empty()) s += ' ';
      s += e.name;
    }
  return s.c_str();
}

void require_cpu_features_slow(unsigned need) {
  const unsigned have = detect_cpu_features();
  const unsigned missing = need & ~have;
  if (missing != 0) {
    throw UnsupportedCpuError(std::string("bite: this CPU lacks ") + cpu_feature_names(missing) +
                              ", which this build of the library was compiled for (BITE_ARCH=x86-64-v3 or "
                              "-mavx2/-mfma in the compiler flags). Rebuild with -DBITE_ARCH=portable and without "
                              "those flags, or run on a CPU with AVX2 and FMA (Haswell/Zen or newer).");
  }
  g_cpu_verified.fetch_or(need, std::memory_order_relaxed);
}

void cpu_check_set_present_for_test(unsigned present) noexcept {
  g_present_mask.store(present, std::memory_order_relaxed);
  g_cpu_verified.store(0, std::memory_order_relaxed);
}

}  // namespace bite::detail
