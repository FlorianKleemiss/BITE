// Run-time ISA dispatch of the integral kernels (internal header).
//
// A portable x86-64 build (BITE_ARCH=portable, no -mavx2/-mfma from the parent) compiles the kernel translation
// units listed in CMakeLists.txt (BITE_AVX2_DISPATCH_SOURCES) twice: once with the build's own flags (the baseline,
// SSE2) and once more as an AVX2 + FMA copy (generated wrapper cmake/isa_avx2_tu.cpp.in: the same source under
// `#pragma clang attribute push(target("avx2,fma"))`, with BITE_ISA_AVX2_TU defined). The copy's external functions
// live in the inline namespace `avx2` (BITE_ISA_BEGIN / BITE_ISA_END around their declarations and definitions), so
// inside the copy every call between dispatched kernels stays in the AVX2 code, and the baseline definition of each
// such function starts with BITE_ISA_TRY_AVX2(f(args)): on a CPU with AVX2 + FMA (and the OS saving the ymm state,
// XCR0) it forwards to avx2::f once per call (one relaxed load of a cached flag). The CPU is asked once per process
// (bite_cpu_missing_features, the CPUID / XGETBV code of the load-time guard in core/cpu_guard.cpp).
//
// Builds compiled for AVX2 + FMA anyway (BITE_ARCH=x86-64-v3 / native, or a parent's -mavx2 -mfma) and builds with
// the dispatch off (BITE_AVX2_DISPATCH=OFF, MSVC / clang-cl, GCC, non-x86) do not define BITE_AVX2_DISPATCH_ENABLED:
// the macros below are then empty and the kernels are exactly the code they were before.
//
// Rules for a dispatched translation unit (docs/implementation.md, build section, BITE_AVX2_DISPATCH):
//   * everything it defines lives either in an anonymous namespace (internal linkage: the AVX2 copy has its own) or
//     between BITE_ISA_BEGIN / BITE_ISA_END, matching its header declaration; a definition outside both would be a
//     duplicate symbol of the baseline (link error) or a weak symbol whose AVX2 copy the linker may pick for the
//     baseline (SIGILL on CPUs without AVX2). tests/isa_dispatch_objs.sh disassembles every object of a portable
//     build and fails on any such symbol and on any VEX instruction outside the avx2 namespace / copies.
//   * no global with a dynamic initialiser (none would run before the CPU check, but the copy must stay inert);
//   * ISA-dependent code tests BITE_ISA_HW_FMA / math/simd.hpp's macros, never __FMA__ / __AVX2__ directly (the
//     copy is compiled with the target attribute, which does not define those macros).
#pragma once

#if defined(BITE_ISA_AVX2_TU)
#define BITE_ISA_BEGIN inline namespace avx2 {
#define BITE_ISA_END }
#define BITE_ISA_DISPATCH 0
#else
#define BITE_ISA_BEGIN
#define BITE_ISA_END
#if defined(BITE_AVX2_DISPATCH_ENABLED) && !(defined(__AVX2__) && defined(__FMA__))
#define BITE_ISA_DISPATCH 1
#else
#define BITE_ISA_DISPATCH 0
#endif
#endif

// Hardware FMA in this translation unit (the AVX2 copies always; otherwise as the compiler flags say)
#if defined(BITE_ISA_AVX2_TU) || defined(__FMA__) || defined(__ARM_FEATURE_FMA) || defined(__aarch64__) || \
    defined(_M_ARM64)
#define BITE_ISA_HW_FMA 1
#else
#define BITE_ISA_HW_FMA 0
#endif

#if BITE_ISA_DISPATCH
#include <atomic>
#endif

namespace bite::isa {

#if BITE_ISA_DISPATCH
extern std::atomic<int> g_avx2;  ///< -1 not yet decided, 0 baseline, 1 AVX2 + FMA copies (core/isa.cpp)
int decide_avx2() noexcept;      ///< asks the CPU (once), honours the override; returns 0 / 1
/// True if the AVX2 + FMA copies of the dispatched kernels run in this process.
inline bool avx2() noexcept {
  const int v = g_avx2.load(std::memory_order_relaxed);
  return (v < 0 ? decide_avx2() : v) != 0;
}
#define BITE_ISA_TRY_AVX2(call) \
  do {                          \
    if (::bite::isa::avx2()) return avx2::call; \
  } while (0)
#else
#define BITE_ISA_TRY_AVX2(call) \
  do {                          \
  } while (0)
#endif

/// 1 if this build contains the AVX2 + FMA copies of the kernels (portable x86-64 build with the dispatch on)
bool avx2_compiled() noexcept;
/// The kernel set in use: 1 = AVX2 + FMA copies, 0 = baseline (also when the copies are not compiled in, the CPU or
/// OS lacks AVX2 / FMA, the environment variable BITE_ISA selected the baseline at the first kernel call, or the test
/// hook below forced it).
int active() noexcept;
/// Meaning of a BITE_ISA value (read once, at the first kernel call, in builds with the copies): 0 = automatic
/// (unset, empty, "auto", "avx2", "1", "on": the AVX2 copies where the CPU has AVX2 + FMA), 1 = baseline ("baseline",
/// "sse2", "0", "off"), -1 = unknown. Case and surrounding white space are ignored. An unknown value selects the
/// baseline (the kernels that run everywhere) with one line on stderr.
int parse_env(const char* value) noexcept;
/// Test hook: mode 0 forces the baseline kernels, 1 the AVX2 copies (only if compiled in and the CPU has them),
/// -1 returns to the automatic choice. Not thread-safe against running kernels: call it between computations.
/// Returns active() after the change.
int set_mode(int mode) noexcept;

}  // namespace bite::isa
