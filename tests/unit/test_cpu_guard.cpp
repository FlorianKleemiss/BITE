// The load-time CPU check (src/core/cpu_guard.cpp): the supported case in-process, the forced failure in a child
// process (the guard abort()s before main()). The instruction-level proof that the guard object contains no AVX/BMI
// instruction is the ctest entry unit.cpu_guard_isa (tests/cpu_guard_isa.cmake).
#include "doctest.h"
#include "bite/bite.h"
#include "bite/bite.hpp"
#include "core/cpu_features.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>

#if defined(__linux__)
#include <dlfcn.h>
#include <limits.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

TEST_CASE("cpu guard: this host has what the build was compiled for") {
  CHECK(bite::cpu_supported());
  CHECK(bite_cpu_supported() == 1);
  unsigned char miss[BITE_ISA_COUNT];
  unsigned char none[BITE_ISA_COUNT] = {};
  CHECK(bite_cpu_missing_isa(bite_compiled_isa, miss) == 0);
  CHECK(bite_cpu_missing_isa(none, miss) == 0);
}

TEST_CASE("cpu guard: names") {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
  CHECK(std::string(bite_isa_name(BITE_ISA_AVX2)) == "AVX2");
  CHECK(std::string(bite_isa_name(BITE_ISA_AVX512VNNI)) == "AVX512VNNI");
#else  // no x86 feature table in the guard
  CHECK(std::string(bite_isa_name(BITE_ISA_AVX2)) == "?");
#endif
  CHECK(std::string(bite_isa_name(BITE_ISA_COUNT)) == "?");
}

#if defined(__linux__) && defined(BITE_CPU_GUARD_HOOK_LINKED)
namespace {
// runs this very executable with `--version` (the guard runs before main) and the hook environment; returns the wait
// status and the combined output
int run_self(const char* hide, std::string& out) {
  char exe[PATH_MAX];
  const ssize_t n = readlink("/proc/self/exe", exe, sizeof exe - 1);
  REQUIRE(n > 0);
  exe[n] = 0;
  // exec: otherwise dash (sh on Debian/Ubuntu) adds its own line "Aborted" to the output
  const std::string cmd = std::string("exec env ") + (hide ? std::string("BITE_CPU_GUARD_TEST_HIDE=") + hide + " " : "") +
                          "\"" + exe + "\" --version 2>&1";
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
  st = run_self("AVX2", out);  // pretend the build needs AVX2 and the CPU lacks it
  const bool died = WIFSIGNALED(st) || WEXITSTATUS(st) != 0;
  CHECK(died);
  CHECK(out.find("lacks AVX2,") != std::string::npos);
  CHECK(out.find("BITE_ARCH=") != std::string::npos);
  CHECK(out.find("-DBITE_ARCH=portable") != std::string::npos);
  CHECK(std::count(out.begin(), out.end(), '\n') == 1);  // one line
  CHECK(out.find("doctest") == std::string::npos);  // main() never ran
  st = run_self("AVX512F,FMA,AVX512VNNI,VPCLMULQDQ", out);
  CHECK(out.find("FMA") != std::string::npos);
  CHECK(out.find("AVX512F") != std::string::npos);
  CHECK(out.find("AVX512VNNI") != std::string::npos);
  CHECK(out.find("VPCLMULQDQ") != std::string::npos);
  CHECK(out.find("AVX2") == std::string::npos);  // only the named ones
  st = run_self("AVX", out);  // a name that is a prefix of others must not select them
  CHECK(out.find("lacks AVX,") != std::string::npos);
  CHECK(out.find("AVX2") == std::string::npos);
  st = run_self("NOSUCH", out);  // unknown names are ignored: no hide, normal run
  CHECK(WIFEXITED(st));
  CHECK(WEXITSTATUS(st) == 0);
}
#endif

#if defined(__linux__) && defined(BITE_SHARED)
// XREV2_W10 F5: the ISA helpers of src/core/cpu_features.h are internal (not in bite.h); libbite.so must not export
// them (they would become ABI once a program links them). Looked up in the library's own handle, not in this
// executable (which has its own copies, see CMakeLists.txt).
TEST_CASE("cpu guard: libbite.so does not export the internal ISA symbols") {
  Dl_info info{};
  REQUIRE(dladdr(static_cast<const void*>(bite_version_string()), &info) != 0);  // a string of the library's rodata
  REQUIRE(info.dli_fname != nullptr);
  void* h = dlopen(info.dli_fname, RTLD_LAZY | RTLD_NOLOAD);
  REQUIRE(h != nullptr);
  CHECK(dlsym(h, "bite_cpu_supported") != nullptr);
  for (const char* name : {"bite_compiled_isa", "bite_isa_name", "bite_cpu_missing_isa", "bite_cpu_guard_anchor"}) {
    CAPTURE(name);
    CHECK(dlsym(h, name) == nullptr);
  }
  dlclose(h);
}
#endif
