// BITE_TEST_TIME_SCALE: multiplies the limit of every in-test watchdog (float > 0, default 1). Meant for slow
// builds (sanitizers, valgrind, emulators); see docs/verification.md, "Test time scaling". Invalid values count as 1.
#pragma once
#include <cstdlib>

namespace bite::testing {
inline double time_scale() {
  static const double s = [] {
    const char* e = std::getenv("BITE_TEST_TIME_SCALE");
    if (e == nullptr || *e == 0) return 1.0;
    char* end = nullptr;
    const double v = std::strtod(e, &end);
    return (end != e && *end == 0 && v > 0.0 && v < 1e6) ? v : 1.0;
  }();
  return s;
}
}  // namespace bite::testing
