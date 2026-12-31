// Small-class steps of the four-centre ERI kernel (integrals/coulomb_4c_small.hpp) with outer pair L = 2:
// one of four groups of explicit instantiations that compile in parallel (see the header).
#define BITE_C4_SMALL_DEFINE
#include "integrals/coulomb_4c_small.hpp"

namespace bite::kernel {
BITE_ISA_BEGIN
BITE_C4_SMALL_INSTANTIATE(2, 0, false)
BITE_C4_SMALL_INSTANTIATE(2, 0, true)
BITE_C4_SMALL_INSTANTIATE(2, 1, false)
BITE_C4_SMALL_INSTANTIATE(2, 1, true)
BITE_C4_SMALL_INSTANTIATE(2, 2, false)
BITE_C4_SMALL_INSTANTIATE(2, 2, true)
BITE_C4_SMALL_INSTANTIATE(2, 3, false)
BITE_C4_SMALL_INSTANTIATE(2, 3, true)
BITE_ISA_END
}  // namespace bite::kernel
