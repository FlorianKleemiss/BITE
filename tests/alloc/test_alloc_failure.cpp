// Allocation failure (i58, audit/NEXT_W12.md item 1): the global operator new of this executable (bite_tests_alloc,
// separate because the replacement is process-wide) can be told to fail exactly once, after k further
// allocations. For every k up to the allocations of one call, a driver at 4 threads either succeeds or throws
// std::bad_alloc (C API: BITE_ERR_OUT_OF_MEMORY) -- never std::terminate (which a throw from a destructor, a
// noexcept function or out of an OpenMP region would cause; ~PooledArena -> ArenaPool::release -> free_.push_back
// did, the first arena returned after release_memory() always allocates) -- nothing leaks (operator new blocks
// alive before and after the sweep, both after release_memory(); Workspace::add_block leaked its block when growing
// its block list failed, i59) -- and the next call is bit-identical.
// The hook is compiled out under ASan / TSan (they own operator new) and on Windows (a DLL build has its own
// operator new); where the library's allocations do not reach it, the test says so and checks nothing.
#include <doctest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <functional>
#include <limits>
#include <new>
#include <string>
#include <vector>

#include "bite/bite.h"
#include "bite/bite.hpp"
#include "bite/density_fitting.hpp"
#include "bite/ecp.hpp"
#include "bite/fock.hpp"
#include "common/contracted.hpp"
#include "common/molecules.hpp"
#include "integrals/ecp_kernel.hpp"

#if defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer) || __has_feature(memory_sanitizer)
#define BITE_ALLOC_HOOK 0
#endif
#endif
#if !defined(BITE_ALLOC_HOOK) && (defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__) || defined(_WIN32))
#define BITE_ALLOC_HOOK 0
#endif
#ifndef BITE_ALLOC_HOOK
#define BITE_ALLOC_HOOK 1
#endif

namespace {
std::atomic<long> g_countdown{-1};  // < 0: never fail; k >= 0: the (k + 1)-th allocation from now fails, once
std::atomic<long> g_allocs{0};
std::atomic<std::size_t> g_max_bytes{0};  // > 0: every larger request fails (as under a commit limit)
std::atomic<long> g_refused{0};           // requests refused for their size
std::atomic<long> g_live{0};  // blocks from operator new not yet deleted (leak check)

#if BITE_ALLOC_HOOK
bool fail_now() noexcept {
  g_allocs.fetch_add(1, std::memory_order_relaxed);
  if (g_countdown.load(std::memory_order_relaxed) < 0) return false;
  return g_countdown.fetch_sub(1, std::memory_order_relaxed) == 0;
}
void* do_alloc(std::size_t n, std::size_t al) noexcept {
  if (fail_now()) return nullptr;
  const std::size_t most = g_max_bytes.load(std::memory_order_relaxed);
  if (most != 0 && n > most) {
    g_refused.fetch_add(1, std::memory_order_relaxed);
    return nullptr;
  }
  if (n == 0) n = 1;
  void* p = nullptr;
  if (al <= alignof(std::max_align_t))
    p = std::malloc(n);
  else if (posix_memalign(&p, al, n) != 0)
    p = nullptr;
  if (p) g_live.fetch_add(1, std::memory_order_relaxed);
  return p;
}
void hook_free(void* p) noexcept {
  if (!p) return;
  g_live.fetch_sub(1, std::memory_order_relaxed);
  std::free(p);
}
void* must(void* p) {
  if (!p) throw std::bad_alloc();
  return p;
}
#endif
}  // namespace

#if BITE_ALLOC_HOOK
void* operator new(std::size_t n) { return must(do_alloc(n, 0)); }
void* operator new[](std::size_t n) { return must(do_alloc(n, 0)); }
void* operator new(std::size_t n, std::align_val_t a) { return must(do_alloc(n, static_cast<std::size_t>(a))); }
void* operator new[](std::size_t n, std::align_val_t a) { return must(do_alloc(n, static_cast<std::size_t>(a))); }
void* operator new(std::size_t n, const std::nothrow_t&) noexcept { return do_alloc(n, 0); }
void* operator new[](std::size_t n, const std::nothrow_t&) noexcept { return do_alloc(n, 0); }
void* operator new(std::size_t n, std::align_val_t a, const std::nothrow_t&) noexcept {
  return do_alloc(n, static_cast<std::size_t>(a));
}
void* operator new[](std::size_t n, std::align_val_t a, const std::nothrow_t&) noexcept {
  return do_alloc(n, static_cast<std::size_t>(a));
}
void operator delete(void* p) noexcept { hook_free(p); }
void operator delete[](void* p) noexcept { hook_free(p); }
void operator delete(void* p, std::size_t) noexcept { hook_free(p); }
void operator delete[](void* p, std::size_t) noexcept { hook_free(p); }
void operator delete(void* p, std::align_val_t) noexcept { hook_free(p); }
void operator delete[](void* p, std::align_val_t) noexcept { hook_free(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { hook_free(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { hook_free(p); }
void operator delete(void* p, const std::nothrow_t&) noexcept { hook_free(p); }
void operator delete[](void* p, const std::nothrow_t&) noexcept { hook_free(p); }
void operator delete(void* p, std::align_val_t, const std::nothrow_t&) noexcept { hook_free(p); }
void operator delete[](void* p, std::align_val_t, const std::nothrow_t&) noexcept { hook_free(p); }
#endif

using namespace bite;

namespace {
/// Allocations of one call of f (after release_memory(), as in the sweep).
template <class F>
long allocs_per_call(F&& f) {
  release_memory();
  const long a0 = g_allocs.load();
  f();
  return g_allocs.load() - a0;
}

/// For k = 0 .. allocations of one call: release_memory() (empties the arena pool, whose list then has to grow
/// again), one injected failure after k allocations; f must succeed or throw std::bad_alloc. Returns the number
/// of calls that ended in std::bad_alloc.
template <class F>
long sweep(F&& f, long ncall) {
  long failed = 0;
  for (long k = 0; k <= ncall; ++k) {
    release_memory();
    g_countdown.store(k);
    try {
      f();
    } catch (const std::bad_alloc&) {
      ++failed;
    }
    g_countdown.store(-1);
  }
  return failed;
}
}  // namespace

TEST_CASE("allocation failure: drivers throw std::bad_alloc (never terminate) and work afterwards") {
  const auto at = testing::water();
  const Basis orb = testing::load_basis(at, "def2-svp"), aux = testing::load_basis(at, "def2-universal-jkfit");
  ExecOptions o;
  o.nthreads = 4;
  const std::size_t n = orb.nbf();
  std::vector<double> D(n * n, 0.0);
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < n; ++j) D[i * n + j] = 1.0 / static_cast<double>(2 + i + j);

  const std::vector<double> V = coulomb_2c(aux, o), T = coulomb_3c(orb, aux, o);
  const JKResult jk = build_jk(orb, D, true, true, o);
  const std::vector<double> g = contract_3c_density(orb, aux, FitMetric::Coulomb, D, o);

  const long n2c = allocs_per_call([&] { (void)coulomb_2c(aux, o); });
  if (n2c == 0) {
    MESSAGE("the library's allocations do not reach this executable's operator new: nothing checked");
    return;
  }
  struct Case {
    std::string name;
    std::function<void()> call;
    std::function<bool()> same;
  };
  std::vector<double> r;
  JKResult rjk;
  const std::vector<Case> cases = {
      {"coulomb_2c", [&] { r = coulomb_2c(aux, o); }, [&] { return r == V; }},
      {"coulomb_3c", [&] { r = coulomb_3c(orb, aux, o); }, [&] { return r == T; }},
      {"build_jk", [&] { rjk = build_jk(orb, D, true, true, o); }, [&] { return rjk.J == jk.J && rjk.K == jk.K; }},
      {"contract_3c_density", [&] { r = contract_3c_density(orb, aux, FitMetric::Coulomb, D, o); },
       [&] { return r == g; }},
  };
  for (const Case& c : cases) {
    CAPTURE(c.name);
    const long ncall = allocs_per_call(c.call);
    release_memory();
    const long live0 = g_live.load();
    const long failed = sweep(c.call, ncall);
    release_memory();
    CHECK(g_live.load() == live0);  // no block leaked by an injected failure (i59: Workspace::add_block)
    MESSAGE(c.name << ": " << ncall << " allocations per call, " << failed << " injected failures gave std::bad_alloc");
    CHECK(failed > 0);
    c.call();  // after all the failures: the same bits
    CHECK(c.same());
  }
}

TEST_CASE("allocation failure: the C API returns BITE_ERR_OUT_OF_MEMORY") {
  const auto at = testing::water();
  const Basis aux = testing::load_basis(at, "def2-universal-jkfit");
  std::vector<int> l, np, nc;
  std::vector<double> ctr, ex, co;
  for (const Shell& s : aux.input_shells()) {
    l.push_back(s.l);
    np.push_back(static_cast<int>(s.exponents.size()));
    nc.push_back(1);
    ctr.insert(ctr.end(), s.center.begin(), s.center.end());
    ex.insert(ex.end(), s.exponents.begin(), s.exponents.end());
    co.insert(co.end(), s.coefficients.begin(), s.coefficients.begin() + static_cast<std::ptrdiff_t>(s.exponents.size()));
  }
  bite_basis* b = nullptr;
  REQUIRE(bite_basis_create(&b, static_cast<int64_t>(l.size()), l.data(), ctr.data(), np.data(), nc.data(), ex.data(),
                            static_cast<int64_t>(ex.size()), co.data(), static_cast<int64_t>(co.size()), 1,
                            BITE_NORM_UNIT) == BITE_OK);
  bite_exec_options opts;
  REQUIRE(bite_exec_options_init(&opts) == BITE_OK);
  opts.nthreads = 4;
  std::vector<double> ref(aux.nbf() * aux.nbf()), out(aux.nbf() * aux.nbf());
  const int64_t nout = static_cast<int64_t>(out.size());
  REQUIRE(bite_coulomb_2c(b, ref.data(), nout, &opts) == BITE_OK);
  release_memory();
  const long a0 = g_allocs.load();
  REQUIRE(bite_coulomb_2c(b, out.data(), nout, &opts) == BITE_OK);
  const long ncall = g_allocs.load() - a0;
  if (ncall == 0) {
    MESSAGE("the library's allocations do not reach this executable's operator new: nothing checked");
    bite_basis_destroy(b);
    return;
  }
  release_memory();
  const long live0 = g_live.load();
  long oom = 0, other = 0;
  for (long k = 0; k <= ncall; ++k) {
    release_memory();
    g_countdown.store(k);
    const int rc = bite_coulomb_2c(b, out.data(), nout, &opts);
    g_countdown.store(-1);
    if (rc == BITE_ERR_OUT_OF_MEMORY)
      ++oom;
    else if (rc != BITE_OK)
      ++other;
  }
  MESSAGE("bite_coulomb_2c: " << ncall << " allocations per call, " << oom << " BITE_ERR_OUT_OF_MEMORY");
  CHECK(oom > 0);
  CHECK(other == 0);
  release_memory();
  CHECK(g_live.load() == live0);
  REQUIRE(bite_coulomb_2c(b, out.data(), nout, &opts) == BITE_OK);
  CHECK(out == ref);
  bite_basis_destroy(b);
}

namespace {
std::vector<EcpCenter> made_up_ecp(const std::array<double, 3>& at) {
  EcpCenter c;
  c.position = at;
  c.atom = 0;
  c.potential.lmax = 3;
  c.potential.local = {{2, 1.0, -0.5}};
  c.potential.semilocal = {{{2, 2.0, 3.0}}, {{2, 1.5, -1.0}}, {{2, 1.2, 0.7}}};
  return {c};
}
struct SizeLimit {  // requests above `bytes` fail while it lives
  explicit SizeLimit(std::size_t bytes) {
    g_refused.store(0);
    g_max_bytes.store(bytes);
  }
  ~SizeLimit() { g_max_bytes.store(0); }
};
constexpr std::size_t kMiB = std::size_t{1} << 20;
}  // namespace

// The angular tables of the ECP functions lie in one block of 64 MiB per thread; 16 and 4 MiB are tried if the system
// refuses it (W53 Q54). Same bits with every size, std::bad_alloc and no leak if all three are refused.
TEST_CASE("allocation failure: the ECP functions fall back to a smaller table block") {
  const auto at = testing::water();
  const Basis orb = testing::load_basis(at, "def2-svp");
  const std::vector<EcpCenter> cs = made_up_ecp(at[0].position);
  const std::size_t n = orb.nbf();
  std::vector<double> D(n * n);
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < n; ++j) D[i * n + j] = 1.0 / static_cast<double>(2 + i + j);
  const std::vector<int> atoms{0, 1, 2};
  ExecOptions o;
  o.nthreads = 4;
  const std::vector<std::function<std::vector<double>()>> f = {
      [&] { return ecp(orb, cs, o); }, [&] { return ecp_gradient(orb, cs, D, o); },
      [&] { return ecp_hessian(orb, cs, D, o); }, [&] { return ecp_deriv_atoms(orb, cs, atoms, o); }};
  if (allocs_per_call([&] { (void)f[0](); }) == 0) {
    MESSAGE("the library's allocations do not reach this executable's operator new: nothing checked");
    return;
  }
  for (std::size_t k = 0; k < f.size(); ++k) {
    CAPTURE(k);
    const std::vector<double> ref = f[k]();
    for (const std::size_t limit : {20 * kMiB, 5 * kMiB}) {
      std::vector<double> r;
      {
        const SizeLimit lim(limit);
        r = f[k]();
      }
      CHECK(g_refused.load() > 0);
      CHECK(r == ref);
    }
    release_memory();
    const long live0 = g_live.load();
    {
      const SizeLimit lim(2 * kMiB);
      CHECK_THROWS_AS((void)f[k](), std::bad_alloc);
    }
    release_memory();
    CHECK(g_live.load() == live0);
    CHECK(f[k]() == ref);
  }
  // one failure at each of the first 300 allocations of a call: a refused 64 MiB block alone is no error
  const std::vector<double> ref = f[1]();
  const long ncall = allocs_per_call([&] { (void)f[1](); });
  release_memory();
  const long live0 = g_live.load();
  int wrong = 0;
  const long failed = sweep([&] { if (f[1]() != ref) ++wrong; }, std::min(ncall, 300L));
  release_memory();
  CHECK(failed > 0);
  CHECK(wrong == 0);
  CHECK(g_live.load() == live0);
}

// The kernel alone, one Scratch over many directions: the tables need more than the 4 MiB block, so it is emptied while
// Scratch::ang_fast points into it. A pointer left over would give the values of another table.
TEST_CASE("allocation failure: ECP tables in a 4 MiB block that is emptied and refilled") {
  const auto at = testing::water();
  const Basis orb = testing::load_basis(at, "def2-tzvp");
  std::vector<EcpCenter> cs;
  for (int k = 0; k < 6; ++k) cs.push_back(made_up_ecp({0.3 + 0.4 * k, -0.7 + 0.3 * k, 0.5 - 0.2 * k})[0]);
  const auto run = [&](ecpk::Scratch& s) {
    std::vector<double> all;
    for (std::size_t i = 0; i < orb.nshell(); ++i)
      for (std::size_t j = 0; j <= i; ++j)
        for (const EcpCenter& c : cs) {
          const ShellView a = orb.shell(i), b = orb.shell(j);
          std::vector<double> blk(static_cast<std::size_t>(a.ncontr * ncart(a.l) * b.ncontr * ncart(b.l)), 0.0);
          ecpk::cart_block(a, b, c.potential, c.position.data(), blk.data(), s);
          all.insert(all.end(), blk.begin(), blk.end());
        }
    return all;
  };
  ecpk::Scratch big, small;
  const std::vector<double> ref = run(big);
  CHECK(big.ang_cap == ecpk::Scratch::kAngSizes[0]);
  MESSAGE("tables: " << big.ang_doubles * sizeof(double) << " bytes");
  REQUIRE(big.ang_doubles > 2 * ecpk::Scratch::kAngSizes[2]);  // so the small block below is emptied at least twice
  std::vector<double> r;
  {
    const SizeLimit lim(5 * kMiB);
    r = run(small);
  }
  if (g_refused.load() == 0) {
    MESSAGE("the library's allocations do not reach this executable's operator new: nothing checked");
    return;
  }
  CHECK(small.ang_cap == ecpk::Scratch::kAngSizes[2]);
  CHECK(r == ref);
  // all sizes refused: std::bad_alloc, and the same Scratch works afterwards
  ecpk::Scratch none;
  {
    const SizeLimit lim(2 * kMiB);
    CHECK_THROWS_AS((void)run(none), std::bad_alloc);
  }
  CHECK(none.ang_doubles == 0);
  CHECK(run(none) == ref);
}

TEST_CASE("allocation failure: a store of point potentials is of use after a call that failed while it stored") {
  const Basis orb = testing::load_basis(testing::water(), "def2-svp");
  const std::size_t n = orb.nbf(), np = 300;
  std::vector<double> r(3 * np), F(np * n), G(np * n), ref(np * n);
  for (std::size_t i = 0; i < r.size(); ++i) r[i] = 3.0 * std::sin(1.7 * static_cast<double>(i));
  for (std::size_t i = 0; i < F.size(); ++i) F[i] = std::cos(0.9 * static_cast<double>(i));
  const PointPotentialPlan plan(orb);
  ExecOptions o;
  o.nthreads = 2;
  o.screening.threshold = 1e-11;
  o.single_below = std::numeric_limits<double>::infinity();
  contract_point_potential(plan, np, r.data(), F.data(), ref.data(), o);
  long failed = 0, bad = 0;
  const auto store_and_read = [&](long k) {
    PointPotentialStore store(std::size_t{1} << 30);
    o.pp_store = &store;
    store.begin();
    release_memory();
    g_countdown.store(k);
    try {
      contract_point_potential(plan, np, r.data(), F.data(), G.data(), o);
    } catch (const std::bad_alloc&) {
      ++failed;
    }
    g_countdown.store(-1);
    for (int call = 0; call < 2; ++call) {
      contract_point_potential(plan, np, r.data(), F.data(), G.data(), o);
      for (std::size_t i = 0; i < G.size(); ++i) bad += !(std::fabs(G[i] - ref[i]) < 1e-3);
    }
  };
  const long ncall = allocs_per_call([&] { store_and_read(-1); });
  for (long k = 0; k <= ncall; ++k) store_and_read(k);
  CHECK(bad == 0);
  MESSAGE(failed << " injected failures gave std::bad_alloc");
}
