// The run-time check that the CPU has the features the library was compiled for (src/core/cpu_check.*).
#include "doctest.h"
#include "bite/bite.h"
#include "bite/bite.hpp"
#include "core/cpu_check.hpp"

#include <string>
#include <vector>

using namespace bite;
using namespace bite::detail;

namespace {
struct RestoreCpu {
  ~RestoreCpu() { cpu_check_set_present_for_test(~0u); }
};
}  // namespace

TEST_CASE("cpu check: passes on this host for everything this build was compiled for") {
  cpu_check_set_present_for_test(~0u);
  const unsigned need = compiled_cpu_features();
  CHECK((need & ~detect_cpu_features()) == 0);
  CHECK_NOTHROW(require_cpu_features());
  CHECK_NOTHROW(Engine{Angular::Spherical});
  bite_engine* e = nullptr;
  CHECK(bite_engine_create(&e, 1) == BITE_OK);
  bite_engine_destroy(e);
}

TEST_CASE("cpu check: forced failure gives a clear exception and BITE_ERR_UNSUPPORTED_CPU, not SIGILL") {
  RestoreCpu restore;
  cpu_check_set_present_for_test(0);
  // the slow path directly, whatever this build was compiled for
  try {
    require_cpu_features_slow(kCpuAvx2 | kCpuFma);
    FAIL("no exception");
  } catch (const UnsupportedCpuError& e) {
    const std::string m = e.what();
    CHECK(m.find("AVX2 FMA") != std::string::npos);
    CHECK(m.find("BITE_ARCH=portable") != std::string::npos);
  }
  if (compiled_cpu_features() != 0) {  // build with AVX2/FMA: every entry point must refuse
    CHECK_THROWS_AS(Basis(std::vector<Shell>{}, Angular::Spherical), UnsupportedCpuError);
    CHECK_THROWS_AS(Engine{Angular::Spherical}, UnsupportedCpuError);
    CHECK_THROWS_AS(DerivEngine{Angular::Spherical}, UnsupportedCpuError);
    bite_engine* e = nullptr;
    CHECK(bite_engine_create(&e, 1) == BITE_ERR_UNSUPPORTED_CPU);
    CHECK(e == nullptr);
    CHECK(std::string(bite_last_error()).find("lacks") != std::string::npos);
  } else {  // portable build: nothing to check, entry points must keep working
    CHECK_NOTHROW(Engine{Angular::Spherical});
  }
  cpu_check_set_present_for_test(~0u);
  CHECK_NOTHROW(Engine{Angular::Spherical});  // restored: works again
}
