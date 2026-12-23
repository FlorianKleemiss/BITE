// bite - exception types of the C++ API that callers may want to catch separately.
#pragma once

#include <stdexcept>

namespace bite {

/// Thrown (once per process and feature set, then on every entry) when the library was compiled for CPU features
/// (AVX2, FMA, BMI, ...: -march=x86-64-v3 or a parent project's -mavx2) that the CPU running it lacks. Without the
/// check the program would die with SIGILL. The C API returns BITE_ERR_UNSUPPORTED_CPU and the message is in
/// bite_last_error(). Fix: rebuild with -DBITE_ARCH=portable (and no -mavx2/-mfma) or run on a newer CPU.
class UnsupportedCpuError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

}  // namespace bite
