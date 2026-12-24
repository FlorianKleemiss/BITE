#pragma once

#include <algorithm>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <new>
#include <vector>

#include "bite/config.hpp"
#include "core/portability.hpp"

#if BITE_HAVE_OPENMP
#include <omp.h>
#endif

namespace bite::detail {

inline std::size_t result_size(std::initializer_list<std::size_t> dimensions) {
  if (std::find(dimensions.begin(), dimensions.end(), 0) != dimensions.end()) return 0;
  std::size_t n = 1;
  for (std::size_t dim : dimensions) {
    if (n > std::numeric_limits<std::size_t>::max() / dim) throw std::bad_alloc();
    n *= dim;
  }
  return n;
}

inline std::size_t triangle_size(std::size_t n) {
  if (n == std::numeric_limits<std::size_t>::max()) throw std::bad_alloc();
  return n % 2 == 0 ? result_size({n / 2, n + 1}) : result_size({n, (n + 1) / 2});
}

#if defined(__SANITIZE_ADDRESS__)
#define BITE_RB_ASAN 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
#define BITE_RB_ASAN 1
#endif
#endif

#if BITE_HAVE_OPENMP && (defined(__GLIBCXX__) || defined(_LIBCPP_VERSION)) && !defined(BITE_RB_ASAN)
#define BITE_RB_PARALLEL_FILL 1
/// shortcut: std::vector<double>(n) zero-fills serially and the API must return a std::vector, which cannot adopt
/// memory or skip value-initialisation. After the team has zeroed the reserved capacity, the end pointer (second word
/// of libstdc++'s and libc++'s three-pointer vector) is set to begin + n instead of resize() writing the zeros a second
/// time. The layout is verified once at run time on a probe vector; if it does not match, the caller uses resize().
/// Not used under AddressSanitizer (container annotations) or other standard libraries.
inline bool vector_set_size_unchecked(std::vector<double>& v, std::size_t n, bool probe_only = false) {
  static_assert(sizeof(std::vector<double>) == 3 * sizeof(double*), "vector layout");
  double* w[3];
  std::memcpy(w, static_cast<const void*>(&v), sizeof w);
  if (w[0] != v.data() || w[1] != w[0] + v.size() || w[2] != w[0] + v.capacity() || n > v.capacity()) return false;
  if (probe_only) return true;
  w[1] = w[0] + n;
  std::memcpy(static_cast<void*>(&v), w, sizeof w);
  return v.size() == n;
}
inline bool vector_layout_ok() {
  static const bool ok = [] {
    std::vector<double> v;
    v.reserve(8);
    if (!vector_set_size_unchecked(v, 8, true)) return false;
    return vector_set_size_unchecked(v, 8) && v.size() == 8 && v.capacity() >= 8;
  }();
  return ok;
}
#endif

/// Zero-initialised result vector. std::vector<double>(n) value-initialises serially (memset by one thread plus the
/// first-touch page faults: 34 % of an alanine MP2 run in the dense coulomb_4c). With nthreads > 1 and a large n the
/// capacity is reserved and zeroed by the team in parallel (static chunks: first-touch placement) and the size is then
/// set without a second serial fill. The result is the same zero-filled vector.
inline std::vector<double> result_buffer(std::initializer_list<std::size_t> dimensions, int nthreads = 1) {
  const auto n = result_size(dimensions);
  if (n != 0) guard_double_allocation(n);
#ifdef BITE_RB_PARALLEL_FILL
  constexpr std::size_t parallel_min = std::size_t(1) << 20;  // 8 MiB
  if (nthreads > 1 && n >= parallel_min && !omp_in_parallel() && vector_layout_ok()) {
    std::vector<double> r;
    r.reserve(n);
    double* p = r.data();
    const std::ptrdiff_t chunks = static_cast<std::ptrdiff_t>((n + 4095) / 4096);
#pragma omp parallel for schedule(static) num_threads(nthreads)
    for (std::ptrdiff_t c = 0; c < chunks; ++c) {
      const std::size_t b = static_cast<std::size_t>(c) * 4096;
      const std::size_t e = std::min(n, b + 4096);
      std::memset(p + b, 0, (e - b) * sizeof(double));
    }
    if (vector_set_size_unchecked(r, n)) return r;
    r.resize(n);
    return r;
  }
#else
  (void)nthreads;
#endif
  return std::vector<double>(n);
}

}  // namespace bite::detail
