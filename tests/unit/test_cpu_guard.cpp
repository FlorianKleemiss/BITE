// The load-time CPU check (src/core/cpu_guard.cpp): the supported case in-process, the forced failure in a child
// process (the guard abort()s before main()). The instruction-level proof that the guard object contains no AVX/BMI
// instruction is the ctest entry unit.cpu_guard_isa (tests/cpu_guard_isa.cmake).
#include "doctest.h"
#include "bite/bite.h"
#include "bite/bite.hpp"
#include "core/cpu_features.h"

#include <cstdio>
#include <cstdlib>
#include <string>

#if defined(__linux__)
#include <limits.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

TEST_CASE("cpu guard: this host has what the build was compiled for") {
  CHECK(bite::cpu_supported());
  CHECK(bite_cpu_supported() == 1);
  CHECK(bite_cpu_missing_features(bite_compiled_cpu_features) == 0);
  CHECK(bite_cpu_missing_features(0) == 0);
}

#if defined(__linux__) && defined(BITE_CPU_GUARD_TEST_HOOK)
namespace {
// runs this very executable with `--version` (the guard runs before main) and the hook environment; returns the wait
// status and the combined output
int run_self(const char* hide, std::string& out) {
  char exe[PATH_MAX];
  const ssize_t n = readlink("/proc/self/exe", exe, sizeof exe - 1);
  REQUIRE(n > 0);
  exe[n] = 0;
  const std::string cmd = std::string(hide ? std::string("BITE_CPU_GUARD_TEST_HIDE=") + hide + " " : "") + "\"" + exe +
                          "\" --version 2>&1";
  FILE* p = popen(cmd.c_str(), "r");
  REQUIRE(p != nullptr);
  char buf[256];
  out.clear();
  while (fgets(buf, sizeof buf, p)) out += buf;
  return pclose(p);
}
}  // namespace

TEST_CASE("cpu guard: forced missing feature aborts at load time with a clear message") {
  std::string out;
  int st = run_self(nullptr, out);
  CHECK(WIFEXITED(st));
  CHECK(WEXITSTATUS(st) == 0);
  st = run_self("2", out);  // BITE_CPU_AVX2: pretend the build needs AVX2 and the CPU lacks it
  const bool died = WIFSIGNALED(st) || WEXITSTATUS(st) != 0;
  CHECK(died);
  CHECK(out.find("AVX2") != std::string::npos);
  CHECK(out.find("-DBITE_ARCH=portable") != std::string::npos);
  CHECK(out.find("doctest") == std::string::npos);  // main() never ran
  st = run_self("104", out);  // AVX512F + FMA
  CHECK(out.find("AVX512F") != std::string::npos);
  CHECK(out.find("FMA") != std::string::npos);
}
#endif
