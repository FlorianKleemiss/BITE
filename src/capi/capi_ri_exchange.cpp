// C ABI of bite::RiExchange (include/bite/ri_exchange.hpp).
#include "capi/capi_common.hpp"

struct bite_ri_exchange {
  bite::RiExchange rik;
};

using namespace bite::capi;

namespace {
int compute(bite_ri_exchange* rik, int64_t ndens, const int64_t* ncol, const double* C, int64_t nC, const double* w,
            int64_t nw, double* K, int64_t nK, int* done) {
  return guard([&] {
    require(rik != nullptr, "RI exchange handle is NULL");
    const std::size_t nd = count(ndens, "ndens"), n = rik->rik.nbf();
    require(nd == 0 || ncol != nullptr, "ncol is NULL");
    std::vector<std::size_t> nc;
    std::size_t R = 0;
    for (std::size_t d = 0; d < nd; ++d) {
      nc.push_back(count(ncol[d], "ncol"));
      require(nc.back() <= std::numeric_limits<std::size_t>::max() - R, "too many columns");
      R += nc.back();
    }
    check_in(C, nC, mul(n, R), "C");
    if (w) check_in(w, nw, R, "w");
    else require(nw == 0, "nw must be zero when w is NULL");
    check_out(K, nK, mul(nd, n, n), "K buffer");
    if (done) *done = rik->rik.exchange_if_screened(nd, nc.data(), C, K, w) ? 1 : 0;
    else rik->rik.exchange(nd, nc.data(), C, K, w);
  });
}
}  // namespace

extern "C" {

int bite_ri_exchange_create(bite_ri_exchange** out, const bite_basis* orb, const bite_fitter* fitter,
                            const int64_t* pairs, int64_t npair, const double* B_tensor, int64_t nB, int nthreads,
                            double threshold, int64_t buffer_bytes) {
  if (out) *out = nullptr;
  return guard([&] {
    require(out != nullptr, "out is NULL");
    require(fitter != nullptr, "fitter handle is NULL");
    const bite::Basis& basis = B(orb);
    const std::vector<bite::ShellPair> list = pairs_of(basis, pairs, npair);
    check_in(B_tensor, nB, bite::pair_blocks_size(basis, fitter->fitter.aux(), list), "B tensor");
    bite::RiExchangeOptions op;
    op.nthreads = nthreads;
    op.threshold = threshold;
    if (const std::size_t b = count(buffer_bytes, "buffer_bytes"); b != 0) op.buffer_bytes = b;
    op.workspace_bytes_max = c_workspace_bytes_max();
    *out = new bite_ri_exchange{bite::RiExchange(basis, fitter->fitter, list, B_tensor, op)};
  });
}

int bite_ri_exchange_destroy(bite_ri_exchange* rik) {
  delete rik;
  return BITE_OK;
}

int bite_ri_exchange_compute(bite_ri_exchange* rik, int64_t ndens, const int64_t* ncol, const double* C, int64_t nC,
                             const double* w, int64_t nw, double* K, int64_t nK) {
  return compute(rik, ndens, ncol, C, nC, w, nw, K, nK, nullptr);
}

int bite_ri_exchange_compute_if_screened(bite_ri_exchange* rik, int64_t ndens, const int64_t* ncol, const double* C,
                                         int64_t nC, const double* w, int64_t nw, double* K, int64_t nK, int* done) {
  if (done) *done = 0;
  else return guard([] { require(false, "done is NULL"); });
  return compute(rik, ndens, ncol, C, nC, w, nw, K, nK, done);
}

int bite_ri_exchange_response(bite_ri_exchange* rik, int64_t ndens, const int64_t* ncol, const double* C, int64_t nC,
                              int64_t npert, const double* Y, int64_t nY, double* V, int64_t nV) {
  return guard([&] {
    require(rik != nullptr, "RI exchange handle is NULL");
    const std::size_t nd = count(ndens, "ndens"), np = count(npert, "npert"), n = rik->rik.nbf();
    require(nd == 0 || ncol != nullptr, "ncol is NULL");
    std::vector<std::size_t> nc;
    std::size_t R = 0;
    for (std::size_t d = 0; d < nd; ++d) {
      nc.push_back(count(ncol[d], "ncol"));
      require(nc.back() <= std::numeric_limits<std::size_t>::max() - R, "too many columns");
      R += nc.back();
    }
    const std::size_t one = mul(n, R), all = mul(np, one);
    check_in(C, nC, one, "C");
    check_in(Y, nY, all, "Y");
    check_out(V, nV, all, "V buffer");
    if (all == 0) return;
    std::vector<const double*> y;
    std::vector<double*> v;
    for (std::size_t p = 0; p < np; ++p) {
      y.push_back(Y + p * one);
      for (std::size_t d = 0, c = 0; d < nd; c += nc[d++]) v.push_back(V + p * one + n * c);
    }
    rik->rik.exchange_response(nd, nc.data(), C, np, y.data(), v.data());
  });
}

int bite_ri_exchange_response_bytes(const bite_ri_exchange* rik, int64_t ncol_total, int64_t npert, int64_t* thread_bytes,
                                    int64_t* buffer_bytes) {
  return guard([&] {
    require(rik != nullptr, "RI exchange handle is NULL");
    const std::size_t R = count(ncol_total, "ncol_total"), np = count(npert, "npert");
    if (thread_bytes) *thread_bytes = static_cast<int64_t>(rik->rik.response_thread_bytes(R));
    if (buffer_bytes) *buffer_bytes = static_cast<int64_t>(rik->rik.response_buffer_bytes(R, np));
  });
}

int bite_ri_exchange_thread_bytes(const bite_ri_exchange* rik, int64_t ncol_total, int64_t* bytes) {
  return guard([&] {
    require(rik != nullptr && bytes != nullptr, "NULL argument");
    *bytes = static_cast<int64_t>(rik->rik.thread_bytes(count(ncol_total, "ncol_total")));
  });
}

int bite_ri_exchange_screened(const bite_ri_exchange* rik, int* screened, double* half_fraction,
                              double* product_fraction) {
  return guard([&] {
    require(rik != nullptr, "RI exchange handle is NULL");
    const bite::RiExchangeStats& s = rik->rik.stats();
    if (screened) *screened = s.screened ? 1 : 0;
    if (half_fraction) *half_fraction = s.half_fraction;
    if (product_fraction) *product_fraction = s.product_fraction;
  });
}

}  // extern "C"
