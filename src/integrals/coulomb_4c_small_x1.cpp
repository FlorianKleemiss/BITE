// Small-class steps of the four-centre ERI kernel (integrals/coulomb_4c_small.hpp) with outer pair L = 1:
// one of four groups of explicit instantiations that compile in parallel (see the header).
#define BITE_C4_SMALL_DEFINE
#include "integrals/coulomb_4c_small.hpp"

namespace bite::kernel {
BITE_ISA_BEGIN
BITE_C4_SMALL_INSTANTIATE(1, 0, false)
BITE_C4_SMALL_INSTANTIATE(1, 0, true)
BITE_C4_SMALL_INSTANTIATE(1, 1, false)
BITE_C4_SMALL_INSTANTIATE(1, 1, true)
BITE_C4_SMALL_INSTANTIATE(1, 2, false)
BITE_C4_SMALL_INSTANTIATE(1, 2, true)
BITE_C4_SMALL_INSTANTIATE(1, 3, false)
BITE_C4_SMALL_INSTANTIATE(1, 3, true)
BITE_ISA_END
}  // namespace bite::kernel
