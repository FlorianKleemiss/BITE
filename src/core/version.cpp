#include "bite/bite.hpp"

#include "core/cpu_features.h"
BITE_CPU_GUARD_ANCHOR  // pulls cpu_guard.cpp (load-time CPU check) into every static link of this file

namespace bite {

Version version() noexcept {
  return {BITE_VERSION_MAJOR, BITE_VERSION_MINOR, BITE_VERSION_PATCH};
}

const char* version_string() noexcept { return BITE_VERSION_STRING; }

bool cpu_supported() noexcept { return bite_cpu_missing_features(bite_compiled_cpu_features) == 0; }

const char* build_info() noexcept {
  return "openmp=" BITE_OPENMP_KIND " blas=" BITE_BLAS_KIND " arch=" BITE_ARCH_KIND;
}

}  // namespace bite
