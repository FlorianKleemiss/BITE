// Small-class steps of the four-centre ERI kernel (integrals/coulomb_4c_small.hpp) with outer pair L = 0, and the
// steps of s-type single-row inner pairs (ys1, all outer L):
// one of four groups of explicit instantiations that compile in parallel (see the header).
#define BITE_C4_SMALL_DEFINE
#include "integrals/coulomb_4c_small.hpp"

namespace bite::kernel {
BITE_ISA_BEGIN
BITE_C4_SMALL_INSTANTIATE(0, 0, false)
BITE_C4_SMALL_INSTANTIATE(0, 0, true)
BITE_C4_SMALL_INSTANTIATE(0, 1, false)
BITE_C4_SMALL_INSTANTIATE(0, 1, true)
BITE_C4_SMALL_INSTANTIATE(0, 2, false)
BITE_C4_SMALL_INSTANTIATE(0, 2, true)
BITE_C4_SMALL_INSTANTIATE(0, 3, false)
BITE_C4_SMALL_INSTANTIATE(0, 3, true)
BITE_C4_SMALL_INSTANTIATE_S1(0)
BITE_C4_SMALL_INSTANTIATE_S1(1)
BITE_C4_SMALL_INSTANTIATE_S1(2)
BITE_C4_SMALL_INSTANTIATE_S1(3)
BITE_ISA_END
}  // namespace bite::kernel
