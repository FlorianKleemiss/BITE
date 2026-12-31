// Robustness of the public entry points (W52 q19, docs/robustness.md): a bad input must give the documented error
// (C: a status code and a message in bite_last_error(); C++: the exception type of docs/guide.md section 10) and never
// crash, hang or corrupt memory. Run under san.sh (ASan + UBSan) to make "corrupt memory" visible.
//
// 1. C API table: one row per function, with the arrays / counts / handles / scalars it takes. The harness finds
//    the valid output sizes by bisection (the capacities of the outputs are then EXACT allocations, so any write
//    beyond them is an ASan error), then runs every mutation that applies to the row: an array one element short or
//    long, NULL, zero length, a length that lies, an output one element short, NULL / empty / wrong-angular handles,
//    shell indices and atom indices out of range, negative / huge counts, order, deriv, omega, nthreads, screening,
//    buffer_bytes, non-finite array values. Input mismatches must give BITE_ERR_INVALID_ARGUMENT, a too small
//    output BITE_ERR_BUFFER_TOO_SMALL; where the library may legitimately accept a mutation only "no crash, valid
//    status, non-empty message on failure" is required.
// 2. bite_basis_create / Basis constructor tables.
// 3. C++ API: exception types, DensityFitter, StoredJK, PointPotentialPlan, mo_eri, nested OpenMP regions.
// 4. Corrupted files (StoredJK, basis, ECP).
#include <doctest.h>

#include <array>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <mutex>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "bite/bite.h"
#include "bite/bite.hpp"
#include "bite/density_fitting.hpp"
#include "bite/fock.hpp"
#include "bite/point_potential.hpp"
#include "bite/stored_jk.hpp"
#include "common/time_scale.hpp"

using namespace bite;

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr int64_t kMax = std::numeric_limits<int64_t>::max();
constexpr int64_t kMin = std::numeric_limits<int64_t>::min();

// A hang shows up as a stuck watchdog (the row name is printed), not as a silent ctest timeout.
// The 240 s no-progress limit is multiplied by BITE_TEST_TIME_SCALE (env, default 1; docs/verification.md).
struct Watchdog {
  std::atomic<std::uint64_t> ticks{0};
  std::atomic<const char*> what{nullptr};  // null between the test cases: other tests of the process do not tick
  std::atomic<bool> stop{false};
  std::thread th;
  Watchdog() {
    th = std::thread([this] {
      std::uint64_t last = ~std::uint64_t{0};
      int idle = 0;
      const int limit = static_cast<int>(240.0 * bite::testing::time_scale());
      while (!stop) {
        std::this_thread::sleep_for(std::chrono::seconds(1));
        const auto t = ticks.load();
        const char* const w = what.load();
        if (w && t == last) {
          if (++idle >= limit) {
            std::fprintf(stderr, "WATCHDOG: no progress for %d s in %s\n", limit, w);
            std::abort();
          }
        } else {
          idle = 0;
          last = t;
        }
      }
    });
  }
  ~Watchdog() {
    stop = true;
    th.join();
  }
};
Watchdog& wd() {
  static Watchdog w;
  return w;
}

// First line of every test case: the watchdog runs from here to its end, also when a REQUIRE leaves it early
struct Watched {
  explicit Watched(const char* name) { wd().ticks++, wd().what = name; }
  ~Watched() { wd().what = nullptr; }
  Watched(const Watched&) = delete;
  Watched& operator=(const Watched&) = delete;
};

std::vector<std::string>& failures() {
  static std::vector<std::string> f;
  return f;
}
void fail_row(const std::string& s) { failures().push_back(s); }
void report_failures(const char* part) {
  auto& f = failures();
  for (std::size_t i = 0; i < f.size() && i < 80; ++i) MESSAGE(f[i]);
  CHECK_MESSAGE(f.empty(), part << ": " << f.size() << " robustness failures (listed above)");
  f.clear();
}

// ---------------------------------------------------------------------------------------------------------------
// bases
struct BArgs {
  std::vector<int> l{0, 1, 2, 0, 1};
  std::vector<double> centers{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1.4, 0, 0, 1.4};
  std::vector<int> nprim{2, 1, 1, 2, 1};
  std::vector<int> ncontr{1, 1, 1, 1, 1};
  std::vector<double> exps{3.0, 0.6, 0.8, 0.5, 1.2, 0.3, 0.4};
  std::vector<double> coefs{0.6, 0.5, 1.0, 1.0, 0.7, 0.4, 1.0};
  int64_t nshell = 5, nexps = 7, ncoefs = 7;
  int spherical = 1, norm = BITE_NORM_UNIT;
  int call(bite_basis** out) const {
    return bite_basis_create(out, nshell, l.data(), centers.data(), nprim.data(), ncontr.data(), exps.data(), nexps,
                             coefs.data(), ncoefs, spherical, norm);
  }
};
BArgs aux_args() {
  BArgs a;
  a.l = {0, 1, 2, 3, 0, 1};
  a.centers = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1.4, 0, 0, 1.4};
  a.nprim = {1, 1, 1, 1, 1, 1};
  a.ncontr = {1, 1, 1, 1, 1, 1};
  a.exps = {4.0, 1.0, 0.7, 0.6, 2.0, 0.6};
  a.coefs = {1, 1, 1, 1, 1, 1};
  a.nshell = 6;
  a.nexps = a.ncoefs = 6;
  return a;
}

int64_t N = 13, M = 20, NSH = 5, ASH = 6;
constexpr double kGridPts[9] = {0.3, 0.2, 0.5, 0.1, 0.4, 0.9, 1.3, -0.2, 0.7};  // the PTS slot's points
constexpr int64_t NATOM = 2;
std::size_t CAP = std::size_t{1} << 19;

struct Handles {
  bite_basis *orb = nullptr, *aux = nullptr, *orb_cart = nullptr, *aux_cart = nullptr, *empty = nullptr;
  bite_engine *eng = nullptr, *eng_cart = nullptr;
  bite_deriv_engine *deng = nullptr, *deng_cart = nullptr;
  bite_fitter* fit = nullptr;
  bite_point_potential_plan* plan = nullptr;
  bite_stored_jk* stored = nullptr;
  bite_point_potential_grid* grid = nullptr;  // on the 3 points of the PTS slot
  Handles() {
    BArgs o, a = aux_args();
    REQUIRE(o.call(&orb) == 0);
    REQUIRE(a.call(&aux) == 0);
    o.spherical = a.spherical = 0;
    REQUIRE(o.call(&orb_cart) == 0);
    REQUIRE(a.call(&aux_cart) == 0);
    BArgs e;
    e.nshell = e.nexps = e.ncoefs = 0;
    e.l.clear();
    e.centers.clear();
    e.nprim.clear();
    e.ncontr.clear();
    e.exps.clear();
    e.coefs.clear();
    REQUIRE(e.call(&empty) == 0);
    REQUIRE(bite_engine_create(&eng, 1) == 0);
    REQUIRE(bite_engine_create(&eng_cart, 0) == 0);
    REQUIRE(bite_deriv_engine_create(&deng, 1) == 0);
    REQUIRE(bite_deriv_engine_create(&deng_cart, 0) == 0);
    bite_fit_options fo;
    bite_fit_options_init(&fo);
    fo.exec.nthreads = 1;
    REQUIRE(bite_fitter_create(&fit, aux, &fo) == 0);
    bite_exec_options eo;
    bite_exec_options_init(&eo);
    eo.nthreads = 1;
    REQUIRE(bite_point_potential_plan_create(&plan, orb, &eo) == 0);
    REQUIRE(bite_stored_jk_create(&stored, orb, int64_t{1} << 30, &eo) == 0);
    REQUIRE(bite_point_potential_grid_create(&grid, plan, 3, kGridPts, nullptr, 0, INT64_MAX, &eo) == 0);
  }
  ~Handles() {
    bite_basis_destroy(orb);
    bite_basis_destroy(aux);
    bite_basis_destroy(orb_cart);
    bite_basis_destroy(aux_cart);
    bite_basis_destroy(empty);
    bite_engine_destroy(eng);
    bite_engine_destroy(eng_cart);
    bite_deriv_engine_destroy(deng);
    bite_deriv_engine_destroy(deng_cart);
    bite_fitter_destroy(fit);
    bite_point_potential_plan_destroy(plan);
    bite_stored_jk_destroy(stored);
    bite_point_potential_grid_destroy(grid);  // after its plan: the grid shares the plan's state
  }
};
Handles& H() {
  static Handles h;
  return h;
}

// the bases of the table at hand (the default 13 / 20 function set, or a high angular momentum set)
struct Cur {
  const bite_basis *orb, *aux, *orb_cart, *aux_cart;
  const bite_fitter* fit;
  const bite_point_potential_plan* plan;
  const bite_stored_jk* stored;
  const bite_point_potential_grid* grid;
};
Cur g{};
void use_default() {
  g = {H().orb, H().aux, H().orb_cart, H().aux_cart, H().fit, H().plan, H().stored, H().grid};
  N = 13;
  M = 20;
  NSH = 5;
  ASH = 6;
  CAP = std::size_t{1} << 19;
}
struct Alt {
  bite_basis *orb = nullptr, *aux = nullptr, *orb_cart = nullptr, *aux_cart = nullptr;
  bite_fitter* fit = nullptr;
  bite_point_potential_plan* plan = nullptr;
  bite_stored_jk* stored = nullptr;
  bite_point_potential_grid* grid = nullptr;
  int64_t n = 0, m = 0;
  static BArgs two(int l0, int l1, double e0, int spherical) {
    BArgs a;
    a.l = {l0, l1};
    a.centers = {0, 0, 0, 0, 0, 1.4};
    a.nprim = {1, 1};
    a.ncontr = {1, 1};
    a.exps = {e0, 0.8};
    a.coefs = {1, 1};
    a.nshell = 2;
    a.nexps = a.ncoefs = 2;
    a.spherical = spherical;
    return a;
  }
  bool make(int l0, int l1, int la0, int la1) {
    if (two(l0, l1, 1.0, 1).call(&orb) || two(la0, la1, 1.5, 1).call(&aux) || two(l0, l1, 1.0, 0).call(&orb_cart) ||
        two(la0, la1, 1.5, 0).call(&aux_cart))
      return false;
    bite_basis_nbf(orb, &n);
    bite_basis_nbf(aux, &m);
    bite_exec_options eo;
    bite_exec_options_init(&eo);
    eo.nthreads = 1;
    bite_fit_options fo;
    bite_fit_options_init(&fo);
    fo.exec.nthreads = 1;
    if (bite_fitter_create(&fit, aux, &fo)) fit = nullptr;
    if (bite_point_potential_plan_create(&plan, orb, &eo)) plan = nullptr;
    if (bite_stored_jk_create(&stored, orb, int64_t{1} << 31, &eo)) stored = nullptr;
    if (plan && bite_point_potential_grid_create(&grid, plan, 3, kGridPts, nullptr, 0, INT64_MAX, &eo)) grid = nullptr;
    return true;
  }
  void use(std::size_t cap) {
    g = {orb, aux, orb_cart, aux_cart, fit, plan, stored, grid};
    N = n;
    M = m;
    NSH = 2;
    ASH = 2;
    CAP = cap;
  }
  ~Alt() {
    bite_basis_destroy(orb);
    bite_basis_destroy(aux);
    bite_basis_destroy(orb_cart);
    bite_basis_destroy(aux_cart);
    bite_fitter_destroy(fit);
    bite_point_potential_plan_destroy(plan);
    bite_stored_jk_destroy(stored);
    bite_point_potential_grid_destroy(grid);
  }
};

// ---------------------------------------------------------------------------------------------------------------
// call context
enum Slot { D, C, C2, W, GAM, A, Bv, F, PTS, CHG, XYZ, ORG, O1, O2, SAO, SAA, CATOM, ATOMS, PAIRS, SHELLS, OI, NSLOT };
constexpr bool is_int(int s) { return s >= SAO && s <= OI; }

struct Arr {
  std::vector<double> d;
  std::vector<int64_t> i;
  bool null = false;
  bool has_lie = false;
  int64_t lie = 0;
  std::size_t size = 0;
  void resize(std::size_t n, int slot) {
    size = n;
    if (is_int(slot)) {
      i.assign(n, 0);
    } else {
      d.resize(n);
      for (std::size_t k = 0; k < n; ++k) d[k] = 0.3 / (1.0 + static_cast<double>((k * 7) % 11)) + 0.05;
    }
  }
  const double* dp() const {
    static const double dummy[2] = {0, 0};
    return null ? nullptr : (d.empty() ? dummy : d.data());
  }
  double* dw() {
    static double dummy[2] = {0, 0};
    return null ? nullptr : (d.empty() ? dummy : d.data());
  }
  const int64_t* ip() const {
    static const int64_t dummy[2] = {0, 0};
    return null ? nullptr : (i.empty() ? dummy : i.data());
  }
  int64_t* iw() {
    static int64_t dummy[2] = {0, 0};
    return null ? nullptr : (i.empty() ? dummy : i.data());
  }
  int64_t n() const { return has_lie ? lie : static_cast<int64_t>(size); }
};

struct Ctx {
  const bite_basis *orb, *aux;
  const bite_engine* ceng;
  bite_engine* eng;
  bite_deriv_engine* deng;
  const bite_fitter* fit;
  const bite_point_potential_plan* plan;
  const bite_stored_jk* stored;
  const bite_point_potential_grid* grid;
  bite_exec_options o;
  bool opts_null = false;
  std::array<Arr, NSLOT> a;
  int64_t natom = NATOM, ncharge = 2, npts = 3, ndens = 1, nvec = 1, nterm = 1, nlist = 2, rank = 2, nmo1 = 3, nmo2 = 2,
          nshell_list = 2, npair = 2, q0 = 0, q1 = 5;
  int order = 1, deriv = 1, metric = 0;
  int64_t idx[4] = {2, 1, 3, 0};
  int64_t nw = 0, npair_out = 0;
  double omega = 0.0, threshold = 1e-8;
  Ctx() : orb(g.orb), aux(g.aux), eng(H().eng), deng(H().deng), fit(g.fit), plan(g.plan), stored(g.stored), grid(g.grid) {
    const int64_t k = std::min<int64_t>(NSH, ASH);
    for (int i = 0; i < 4; ++i) idx[i] = std::array<int64_t, 4>{2, 1, 3, 0}[i] % k;
    bite_exec_options_init(&o);
    o.nthreads = 1;
  }
  const bite_exec_options* O() const { return opts_null ? nullptr : &o; }
};

enum Tag : unsigned {
  T_ORB = 1u << 0,
  T_AUX = 1u << 1,
  T_TWO = 1u << 2,  // two bases that must have one angular type
  T_OPTS = 1u << 3,
  T_OMEGA = 1u << 4,  // Coulomb class: opts->omega checked
  T_ATOM = 1u << 5,   // natom / shell_atom arrays
  T_CHG = 1u << 6,    // ncharge
  T_ORDER = 1u << 7,
  T_DERIV = 1u << 8,
  T_NDENS = 1u << 9,  // ndens / nvec / nterm
  T_NPTS = 1u << 10,
  T_IDX = 1u << 11,  // shell indices of the engines (nidx)
  T_LIST = 1u << 12,
  T_ENG = 1u << 13,
  T_BUF = 1u << 14,
  T_RANK = 1u << 15,
  T_PAIRS = 1u << 16,  // pair list with j <= i
  T_SHELLS = 1u << 17,
  T_ENGOMEGA = 1u << 18,
  T_NMO = 1u << 19,
  T_DENG = 1u << 20,
  T_FIT = 1u << 21,
  T_PLAN = 1u << 22,
  T_STORED = 1u << 23,
  T_NPAIR = 1u << 24,
  T_QRANGE = 1u << 25,
  T_THR = 1u << 27,      // a plain threshold argument (ao_shell_radii)
  T_NULLOUT = 1u << 26,  // a NULL output is a size / count query (success)
  T_GRID = 1u << 28,     // a bite_point_potential_grid handle (on the PTS slot's 3 points)
};

struct InSpec {
  int slot;
  int64_t n;
  bool optional = false;
  bool counted = true;  // has an explicit length argument
};

struct Row {
  const char* name;
  unsigned mask;
  int nidx;
  std::vector<InSpec> in;
  std::vector<int> out;      // required outputs with capacity
  std::vector<int> opt_out;  // outputs that may be omitted with NULL and capacity 0
  std::function<int(Ctx&)> call;
};

enum Exp { ANY, REJECT, TOOSMALL, ACCEPT };

struct Stats {
  long calls = 0, rejects = 0;
};
Stats& stats() {
  static Stats s;
  return s;
}

int run(const Row& r, Ctx& c, const std::string& what, Exp e, int want_code = 0) {
  wd().ticks++;
  wd().what = r.name;
  const int st = r.call(c);
  stats().calls++;
  if (st != 0) stats().rejects++;
  if (st < 0 || st > BITE_ERR_INTERNAL) {
    fail_row(std::string(r.name) + " [" + what + "]: invalid status " + std::to_string(st));
    return st;
  }
  if (st != 0) {
    const char* m = bite_last_error();
    if (!m || !*m)
      fail_row(std::string(r.name) + " [" + what + "]: status " + std::to_string(st) + " but empty message");
  }
  if (e == ACCEPT && st != 0)
    fail_row(std::string(r.name) + " [" + what + "]: rejected (status " + std::to_string(st) + ", " + bite_last_error() + "), must be accepted");
  if (e == REJECT && st == 0) fail_row(std::string(r.name) + " [" + what + "]: accepted, must be rejected");
  if (e == REJECT && st != 0 && want_code && st != want_code)
    fail_row(std::string(r.name) + " [" + what + "]: status " + std::to_string(st) + ", expected " +
             std::to_string(want_code) + " (" + bite_last_error() + ")");
  return st;
}

void init_ctx(const Row& r, Ctx& c, const std::map<int, std::size_t>* req) {
  c.a[SAO].resize(NSH, SAO);
  c.a[SAA].resize(ASH, SAA);
  for (int64_t k = 0; k < NSH; ++k) c.a[SAO].i[k] = k >= NSH - 2 ? 1 : 0;
  for (int64_t k = 0; k < ASH; ++k) c.a[SAA].i[k] = k >= ASH - 2 ? 1 : 0;
  c.a[CATOM].resize(2, CATOM);
  c.a[CATOM].i = {0, 1};
  c.a[ATOMS].resize(2, ATOMS);
  c.a[ATOMS].i = {1, 0};
  c.a[PAIRS].resize(4, PAIRS);
  c.a[PAIRS].i = {1, 0, std::min<int64_t>(2, NSH - 1), std::min<int64_t>(1, NSH - 1)};
  c.a[SHELLS].resize(2, SHELLS);
  c.a[SHELLS].i = {std::min<int64_t>(3, NSH - 1), 0};
  c.a[CHG].resize(2, CHG);
  c.a[CHG].d = {1.0, 2.0};
  c.a[XYZ].resize(6, XYZ);
  c.a[XYZ].d = {0.3, 0.2, -0.5, 0.1, 0.4, 1.9};
  c.a[PTS].resize(9, PTS);
  c.a[PTS].d = {0.3, 0.2, 0.5, 0.1, 0.4, 0.9, 1.3, -0.2, 0.7};
  c.a[ORG].resize(3, ORG);
  c.a[ORG].d = {0.1, 0.0, 0.2};
  for (const InSpec& s : r.in) {
    if (s.slot == CHG || s.slot == XYZ || s.slot == PTS || s.slot == ORG || s.slot == SAO || s.slot == SAA ||
        s.slot == CATOM || s.slot == ATOMS || s.slot == PAIRS || s.slot == SHELLS)
      continue;
    c.a[s.slot].resize(static_cast<std::size_t>(s.n), s.slot);
  }
  for (int sl : r.out) c.a[sl].resize(req ? req->at(sl) : CAP, sl);
  for (int sl : r.opt_out) c.a[sl].resize(req ? req->at(sl) : CAP, sl);
}

bool find_sizes(const Row& r, std::map<int, std::size_t>& req, std::string& why) {
  {
    Ctx c;
    init_ctx(r, c, nullptr);
    const int st = r.call(c);
    if (st != 0) {
      why = std::string("valid call failed: status ") + std::to_string(st) + " " + bite_last_error();
      return false;
    }
  }
  std::vector<int> slots = r.out;
  slots.insert(slots.end(), r.opt_out.begin(), r.opt_out.end());
  for (int sl : slots) {
    std::size_t lo = 0, hi = CAP;
    while (lo < hi) {
      const std::size_t mid = lo + (hi - lo) / 2;
      Ctx k;
      init_ctx(r, k, nullptr);
      k.a[sl].resize(mid, sl);
      if (r.call(k) == 0)
        hi = mid;
      else
        lo = mid + 1;
    }
    req[sl] = lo;
  }
  return true;
}

void run_row(const Row& r) {
  static const bool verbose = std::getenv("BITE_ROB_VERBOSE") != nullptr;
  const auto t0 = std::chrono::steady_clock::now();
  struct Timer {
    const Row& r;
    std::chrono::steady_clock::time_point t0;
    bool v;
    ~Timer() {
      if (v)
        std::fprintf(stderr, "row %-48s N=%lld %.2f s\n", r.name, static_cast<long long>(N),
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
  } timer{r, t0, verbose};
  std::map<int, std::size_t> req;
  std::string why;
  if (!find_sizes(r, req, why)) {
    fail_row(std::string(r.name) + ": " + why);
    return;
  }
  auto fresh = [&](Ctx& c) { init_ctx(r, c, &req); };
  {  // exact sizes: the buffers are exact allocations, ASan sees any overrun
    Ctx c;
    fresh(c);
    if (r.call(c) != 0) fail_row(std::string(r.name) + ": valid call at exact sizes fails: " + bite_last_error());
  }
  for (int sl : r.out) {
    const std::size_t n = req[sl];
    if (n > 0) {
      {
        Ctx c;
        fresh(c);
        c.a[sl].resize(n - 1, sl);
        run(r, c, "output one element short", REJECT, BITE_ERR_BUFFER_TOO_SMALL);
      }
      {
        Ctx c;
        fresh(c);
        c.a[sl].resize(0, sl);
        c.a[sl].null = true;
        run(r, c, "output NULL, capacity 0 (size query)", (r.mask & T_NULLOUT) ? ANY : REJECT, (r.mask & T_NULLOUT) ? 0 : BITE_ERR_BUFFER_TOO_SMALL);
      }
      {
        Ctx c;
        fresh(c);
        c.a[sl].null = true;
        run(r, c, "output NULL with capacity", (r.mask & T_NULLOUT) ? ANY : REJECT);
      }
      if (n > 1) {
        Ctx c;
        fresh(c);
        c.a[sl].resize(1, sl);
        run(r, c, "output capacity 1", REJECT, BITE_ERR_BUFFER_TOO_SMALL);
      }
    }
    for (int64_t lie : {int64_t{-1}, kMin}) {
      Ctx c;
      fresh(c);
      c.a[sl].has_lie = true;
      c.a[sl].lie = lie;
      run(r, c, "output capacity lie " + std::to_string(lie), n == 0 ? ANY : REJECT);
    }
    {
      Ctx c;
      fresh(c);
      c.a[sl].resize(n + 7, sl);
      if (r.call(c) != 0) fail_row(std::string(r.name) + ": spare output capacity rejected: " + bite_last_error());
    }
  }
  for (int sl : r.opt_out) {
    const std::size_t n = req[sl];
    if (n > 0) {
      Ctx c;
      fresh(c);
      c.a[sl].resize(n - 1, sl);
      run(r, c, "optional output one element short", REJECT);
    }
    Ctx c;
    fresh(c);
    c.a[sl].resize(0, sl);
    c.a[sl].null = true;
    run(r, c, "optional output omitted", ANY);
  }
  for (const InSpec& s : r.in) {
    const std::size_t n = static_cast<std::size_t>(s.n);
    if (s.counted) {
      auto len = [&](std::size_t m, const char* nm) {
        Ctx c;
        fresh(c);
        c.a[s.slot].resize(m, s.slot);
        run(r, c, std::string("input length ") + nm, (s.optional && m == 0) ? ANY : REJECT, BITE_ERR_INVALID_ARGUMENT);
      };
      if (n > 0) len(n - 1, "one short");
      len(n + 1, "one long");
      if (n > 1) len(n * 2, "doubled");
      len(0, "zero");
      for (int64_t lie : {int64_t{-1}, kMax, kMin, int64_t{1} << 40}) {
        Ctx c;
        fresh(c);
        c.a[s.slot].has_lie = true;
        c.a[s.slot].lie = lie;
        run(r, c, "input length lie " + std::to_string(lie), REJECT, BITE_ERR_INVALID_ARGUMENT);
      }
    }
    if (n > 0) {
      Ctx c;
      fresh(c);
      c.a[s.slot].null = true;
      run(r, c, "input NULL", s.optional ? ANY : REJECT, BITE_ERR_INVALID_ARGUMENT);
    }
    if (!is_int(s.slot) && s.n > 0) {  // non-finite values propagate, no crash
      for (double v : {kNaN, kInf, -kInf, 1e308, -1e308}) {
        Ctx c;
        fresh(c);
        c.a[s.slot].d[0] = v;
        run(r, c, "non-finite value in input array", ANY);
      }
    }
  }
  auto mut = [&](const std::string& nm, Exp e, int code, auto&& f) {
    Ctx c;
    fresh(c);
    f(c);
    run(r, c, nm, e, code);
  };
  const unsigned m = r.mask;
  const bool two = (m & T_TWO) != 0;
  if (m & T_ORB) {
    mut("orb NULL", REJECT, 1, [](Ctx& c) { c.orb = nullptr; });
    mut("orb empty", ANY, 0, [](Ctx& c) { c.orb = H().empty; });
    mut("orb cartesian", two ? REJECT : ANY, 0, [](Ctx& c) { c.orb = g.orb_cart; });
  }
  if (m & T_AUX) {
    mut("aux NULL", REJECT, 1, [](Ctx& c) { c.aux = nullptr; });
    mut("aux empty", ANY, 0, [](Ctx& c) { c.aux = H().empty; });
    mut("aux cartesian", two ? REJECT : ANY, 0, [](Ctx& c) { c.aux = g.aux_cart; });
  }
  if (m & T_ENG) {
    mut("engine NULL", REJECT, 1, [](Ctx& c) { c.eng = nullptr; });
    mut("engine wrong angular type", REJECT, 1, [](Ctx& c) { c.eng = H().eng_cart; });
  }
  if (m & T_DENG) {
    mut("deriv engine NULL", REJECT, 1, [](Ctx& c) { c.deng = nullptr; });
    mut("deriv engine wrong angular type", REJECT, 1, [](Ctx& c) { c.deng = H().deng_cart; });
  }
  if (m & T_THR)
    for (double v : {kNaN, kInf, -kInf, 0.0, -1.0, 1e-300, 1e300})
      mut("threshold " + std::to_string(v), ANY, 0, [v](Ctx& c) { c.threshold = v; });
  if (m & T_FIT) mut("fitter NULL", REJECT, 1, [](Ctx& c) { c.fit = nullptr; });
  if (m & T_PLAN) mut("plan NULL", REJECT, 1, [](Ctx& c) { c.plan = nullptr; });
  if (m & T_STORED) mut("stored NULL", REJECT, 1, [](Ctx& c) { c.stored = nullptr; });
  if (m & T_GRID) mut("grid NULL", REJECT, 1, [](Ctx& c) { c.grid = nullptr; });
  if (m & T_OPTS) {
    mut("opts NULL", ANY, 0, [](Ctx& c) { c.opts_null = true; });
    mut("nthreads 4097", REJECT, 1, [](Ctx& c) { c.o.nthreads = 4097; });
    mut("nthreads INT_MAX", REJECT, 1, [](Ctx& c) { c.o.nthreads = INT_MAX; });
    mut("nthreads -1", ACCEPT, 0, [](Ctx& c) { c.o.nthreads = -1; });
    mut("nthreads INT_MIN", ACCEPT, 0, [](Ctx& c) { c.o.nthreads = INT_MIN; });
    mut("nthreads 0", ACCEPT, 0, [](Ctx& c) { c.o.nthreads = 0; });
    mut("screening 3", REJECT, 1, [](Ctx& c) { c.o.screening = 3; });
    mut("screening -1", REJECT, 1, [](Ctx& c) { c.o.screening = -1; });
    mut("screening INT_MAX", REJECT, 1, [](Ctx& c) { c.o.screening = INT_MAX; });
    mut("threshold NaN (screening on)", REJECT, 1, [](Ctx& c) { c.o.threshold = kNaN; });
    mut("threshold inf (C: must be finite)", REJECT, 1, [](Ctx& c) { c.o.threshold = kInf; });
    mut("threshold -inf (C: must be finite)", REJECT, 1, [](Ctx& c) { c.o.threshold = -kInf; });
    mut("threshold -1", ACCEPT, 0, [](Ctx& c) { c.o.threshold = -1; });
    mut("threshold 0", ACCEPT, 0, [](Ctx& c) { c.o.threshold = 0; });
    mut("threshold NaN, screening off", ANY, 0, [](Ctx& c) {
      c.o.threshold = kNaN;
      c.o.screening = BITE_SCREEN_OFF;
    });
    mut("screening estimate", ANY, 0, [](Ctx& c) { c.o.screening = BITE_SCREEN_ESTIMATE; });
    mut("screening off", ANY, 0, [](Ctx& c) { c.o.screening = BITE_SCREEN_OFF; });
    if (m & T_BUF) {
      mut("buffer_bytes 0", ACCEPT, 0, [](Ctx& c) { c.o.buffer_bytes = 0; });
      mut("buffer_bytes 1", ACCEPT, 0, [](Ctx& c) { c.o.buffer_bytes = 1; });
      mut("buffer_bytes -1", REJECT, 1, [](Ctx& c) { c.o.buffer_bytes = -1; });
      mut("buffer_bytes INT64_MIN", REJECT, 1, [](Ctx& c) { c.o.buffer_bytes = kMin; });
      mut("buffer_bytes INT64_MAX", ANY, 0, [](Ctx& c) { c.o.buffer_bytes = kMax; });
    }
  }
  if (m & T_OMEGA) {
    for (double w : {kNaN, kInf, -kInf, 1e101, -1e101})
      mut("omega " + std::to_string(w), REJECT, 1, [w](Ctx& c) { c.o.omega = w; });
    for (double w : {1e100, -1e100, 1e-300, -1e-300, 0.5, -0.5})
      mut("omega " + std::to_string(w), ANY, 0, [w](Ctx& c) { c.o.omega = w; });
  }
  if (m & T_ENGOMEGA) {
    for (double w : {kNaN, kInf, -kInf, 1e101, -1e101})
      mut("engine omega " + std::to_string(w), REJECT, 1, [w](Ctx& c) { c.omega = w; });
    for (double w : {1e100, -1e100, 0.5, -0.5})
      mut("engine omega " + std::to_string(w), ANY, 0, [w](Ctx& c) { c.omega = w; });
  }
  if (m & T_ATOM) {
    mut("natom 0", REJECT, 1, [](Ctx& c) { c.natom = 0; });
    mut("natom -1", REJECT, 1, [](Ctx& c) { c.natom = -1; });
    mut("natom 1 (shell atom 1 out of range)", REJECT, 1, [](Ctx& c) { c.natom = 1; });
    mut("natom INT64_MAX", REJECT, 0, [](Ctx& c) { c.natom = kMax; });
    mut("natom INT64_MIN", REJECT, 1, [](Ctx& c) { c.natom = kMin; });
    mut("natom 2^40", REJECT, 0, [](Ctx& c) { c.natom = int64_t{1} << 40; });
    mut("natom 3 (valid, unused atom)", ANY, 0, [](Ctx& c) { c.natom = 3; });
    for (const InSpec& s : r.in) {
      const int sl = s.slot;
      if (sl != SAO && sl != SAA && sl != CATOM) continue;
      const bool allow_neg = sl == CATOM;
      for (int64_t v : {int64_t{-2}, kMin, kMax, int64_t{2}, int64_t{INT_MAX}, int64_t{1} << 33}) {
        mut(std::string("shell/charge atom entry ") + std::to_string(v), REJECT, 1, [&](Ctx& c) { c.a[sl].i[0] = v; });
      }
      if (!allow_neg) mut("shell atom entry -1", REJECT, 1, [&](Ctx& c) { c.a[sl].i[0] = -1; });
      else mut("charge atom entry -1 (dropped)", ANY, 0, [&](Ctx& c) { c.a[sl].i[0] = -1; });
      mut("shell atom array NULL", sl == CATOM ? ANY : REJECT, 1, [&](Ctx& c) { c.a[sl].null = true; });
    }
  }
  if (m & T_CHG) {
    mut("ncharge -1", REJECT, 1, [](Ctx& c) { c.ncharge = -1; });
    mut("ncharge INT64_MIN", REJECT, 1, [](Ctx& c) { c.ncharge = kMin; });
    mut("ncharge 0", ANY, 0, [](Ctx& c) { c.ncharge = 0; });
    mut("ncharge INT64_MAX", ANY, 0, [](Ctx& c) { c.ncharge = kMax; });
    mut("ncharge 2^62", ANY, 0, [](Ctx& c) { c.ncharge = int64_t{1} << 62; });
    mut("ncharge 0, arrays NULL", ANY, 0, [](Ctx& c) {
      c.ncharge = 0;
      c.a[CHG].null = c.a[XYZ].null = true;
    });
    mut("NaN charge", ANY, 0, [](Ctx& c) { c.a[CHG].d[0] = kNaN; });
    mut("inf charge position", ANY, 0, [](Ctx& c) { c.a[XYZ].d[0] = kInf; });
    mut("NaN charge position", ANY, 0, [](Ctx& c) { c.a[XYZ].d[1] = kNaN; });
  }
  if (m & T_ORDER) {
    for (int v : {-1, 5, 6, INT_MIN, INT_MAX}) mut("order " + std::to_string(v), REJECT, 1, [v](Ctx& c) { c.order = v; });
    for (int v : {0, 2, 3, 4}) mut("order " + std::to_string(v), ANY, 0, [v](Ctx& c) { c.order = v; });
    mut("origin NaN", ANY, 0, [](Ctx& c) { c.a[ORG].d[0] = kNaN; });
  }
  if (m & T_DERIV) {
    for (int v : {-1, 5, 6, INT_MIN, INT_MAX}) mut("deriv " + std::to_string(v), REJECT, 1, [v](Ctx& c) { c.deriv = v; });
    for (int v : {0, 2, 3}) mut("deriv " + std::to_string(v), ANY, 0, [v](Ctx& c) { c.deriv = v; });
  }
  if (m & T_NDENS) {
    for (int64_t v : {int64_t{-1}, kMin, kMax, int64_t{1} << 40, int64_t{1} << 31, int64_t{1} << 62, int64_t{3}}) {
      mut("ndens/nvec/nterm " + std::to_string(v), REJECT, 0, [v](Ctx& c) { c.ndens = c.nvec = c.nterm = v; });
    }
    mut("ndens/nvec/nterm 0", ANY, 0, [](Ctx& c) { c.ndens = c.nvec = c.nterm = 0; });
  }
  if (m & T_NPTS) {
    for (int64_t v : {int64_t{-1}, kMin, kMax, int64_t{1} << 40, int64_t{1} << 62})
      mut("npts " + std::to_string(v), REJECT, 0, [v](Ctx& c) { c.npts = v; });
    mut("npts 0", ANY, 0, [](Ctx& c) { c.npts = 0; });
    mut("point NaN", ANY, 0, [](Ctx& c) { c.a[PTS].d[0] = kNaN; });
    mut("point inf", ANY, 0, [](Ctx& c) { c.a[PTS].d[4] = kInf; });
    mut("point on a nucleus", ANY, 0, [](Ctx& c) { c.a[PTS].d[0] = c.a[PTS].d[1] = c.a[PTS].d[2] = 0.0; });
  }
  if (m & T_IDX) {
    for (int k = 0; k < r.nidx; ++k)
      for (int64_t v : {int64_t{-1}, kMin, kMax, int64_t{100000}, int64_t{1} << 40})
        mut("shell index " + std::to_string(k) + " = " + std::to_string(v), REJECT, 1,
            [k, v](Ctx& c) { c.idx[k] = v; });
  }
  if (m & T_LIST) {
    mut("natoms_list -1", REJECT, 1, [](Ctx& c) { c.nlist = -1; });
    mut("natoms_list INT64_MIN", REJECT, 1, [](Ctx& c) { c.nlist = kMin; });
    mut("natoms_list 0", ANY, 0, [](Ctx& c) { c.nlist = 0; });
    mut("natoms_list INT64_MAX", ANY, 0, [](Ctx& c) { c.nlist = kMax; });
    mut("natoms_list 2^62", ANY, 0, [](Ctx& c) { c.nlist = int64_t{1} << 62; });
    mut("atoms NULL", REJECT, 1, [](Ctx& c) { c.a[ATOMS].null = true; });
    for (int64_t v : {int64_t{-1}, kMin, kMax, int64_t{2}, int64_t{INT_MAX}})
      mut("atoms entry " + std::to_string(v), REJECT, 1, [v](Ctx& c) { c.a[ATOMS].i[1] = v; });
    mut("atoms repeated", ANY, 0, [](Ctx& c) { c.a[ATOMS].i = {0, 0}; });
  }
  if (m & T_RANK) {
    for (int64_t v : {int64_t{-1}, kMin, kMax, int64_t{1} << 40}) mut("rank " + std::to_string(v), REJECT, 0, [v](Ctx& c) { c.rank = v; });
    mut("rank 0", ANY, 0, [](Ctx& c) { c.rank = 0; });
  }
  if (m & T_NMO) {
    for (int64_t v : {int64_t{-1}, kMin, kMax, int64_t{1} << 40, int64_t{1} << 62})
      mut("nmo " + std::to_string(v), REJECT, 0, [v](Ctx& c) { c.nmo1 = c.nmo2 = v; });
    mut("nmo 0", ANY, 0, [](Ctx& c) { c.nmo1 = c.nmo2 = 0; });
  }
  if (m & T_NPAIR) {
    mut("npair -1", REJECT, 1, [](Ctx& c) { c.npair = -1; });
    mut("npair INT64_MIN", REJECT, 1, [](Ctx& c) { c.npair = kMin; });
    mut("npair 0", ANY, 0, [](Ctx& c) { c.npair = 0; });
    mut("npair INT64_MAX", ANY, 0, [](Ctx& c) { c.npair = kMax; });
    mut("npair 2^62", ANY, 0, [](Ctx& c) { c.npair = int64_t{1} << 62; });
    mut("pairs NULL", REJECT, 1, [](Ctx& c) { c.a[PAIRS].null = true; });
    for (int64_t v : {int64_t{-1}, kMin, kMax, int64_t{100000}, int64_t{NSH}}) {
      mut("pair entry i " + std::to_string(v), REJECT, 1, [v](Ctx& c) { c.a[PAIRS].i[0] = v; });
      mut("pair entry j " + std::to_string(v), REJECT, 1, [v](Ctx& c) { c.a[PAIRS].i[1] = v; });
    }
    if (m & T_PAIRS) mut("pair with j > i", REJECT, 1, [](Ctx& c) { c.a[PAIRS].i = {0, 1, 2, 1}; });
    else mut("pair with j > i (either order allowed)", ANY, 0, [](Ctx& c) { c.a[PAIRS].i = {0, 1, 2, 1}; });
  }
  if (m & T_SHELLS) {
    mut("nshell list -1", REJECT, 1, [](Ctx& c) { c.nshell_list = -1; });
    mut("nshell list INT64_MIN", REJECT, 1, [](Ctx& c) { c.nshell_list = kMin; });
    mut("nshell list 0", ANY, 0, [](Ctx& c) { c.nshell_list = 0; });
    mut("nshell list INT64_MAX", ANY, 0, [](Ctx& c) { c.nshell_list = kMax; });
    mut("shells NULL", REJECT, 1, [](Ctx& c) { c.a[SHELLS].null = true; });
    for (int64_t v : {int64_t{-1}, kMin, kMax, int64_t{NSH}, int64_t{100000}})
      mut("shell list entry " + std::to_string(v), REJECT, 1, [v](Ctx& c) { c.a[SHELLS].i[1] = v; });
  }
  if (m & T_QRANGE) {
    mut("q0 > q1", REJECT, 1, [](Ctx& c) { c.q0 = 4, c.q1 = 2; });
    mut("q1 > naux", REJECT, 1, [](Ctx& c) { c.q1 = M + 1; });
    mut("q0 < 0", REJECT, 1, [](Ctx& c) { c.q0 = -1; });
    mut("q0 INT64_MIN", REJECT, 1, [](Ctx& c) { c.q0 = kMin; });
    mut("q1 INT64_MAX", REJECT, 1, [](Ctx& c) { c.q1 = kMax; });
    mut("q0 = q1", ANY, 0, [](Ctx& c) { c.q0 = c.q1 = 3; });
  }
}

// ---------------------------------------------------------------------------------------------------------------
// the table
#define DP(s) c.a[s].dp(), c.a[s].n()
#define DW(s) c.a[s].dw(), c.a[s].n()
#define IP(s) c.a[s].ip()
#define PD(s) c.a[s].dp()
#define OP c.O()

std::vector<Row> rows() {
  using Sp = InSpec;
  const unsigned P = T_OPTS, X = T_OPTS | T_OMEGA;
  const int64_t nn = N * N, ndat = N * N;
  std::vector<Row> r;
  auto add = [&](const char* name, unsigned mask, int nidx, std::vector<Sp> in, std::vector<int> out,
                 std::vector<int> opt_out, std::function<int(Ctx&)> call) {
    r.push_back(Row{name, mask, nidx, std::move(in), std::move(out), std::move(opt_out), std::move(call)});
  };
  const Sp chg{CHG, 2, false, false}, xyz{XYZ, 6, false, false}, org{ORG, 3, false, false}, pts{PTS, 9, false, false};
  const Sp sao{SAO, NSH, false, false}, saa{SAA, ASH, false, false}, catom{CATOM, 2, true, false};
  const Sp atoms{ATOMS, 2, false, false}, pairs{PAIRS, 4, false, false}, shells{SHELLS, 2, false, false};

  // ---- one- and two-centre whole-tensor drivers
  add("bite_overlap", T_ORB | P, 0, {}, {O1}, {}, [](Ctx& c) { return bite_overlap(c.orb, DW(O1), OP); });
  add("bite_overlap_mixed", T_ORB | T_AUX | T_TWO | P, 0, {}, {O1}, {},
      [](Ctx& c) { return bite_overlap_mixed(c.orb, c.aux, DW(O1), OP); });
  add("bite_kinetic", T_ORB | P, 0, {}, {O1}, {}, [](Ctx& c) { return bite_kinetic(c.orb, DW(O1), OP); });
  add("bite_nuclear", T_ORB | P | T_CHG, 0, {chg, xyz}, {O1}, {},
      [](Ctx& c) { return bite_nuclear(c.orb, c.ncharge, PD(CHG), PD(XYZ), DW(O1), OP); });
  add("bite_pnucp", T_ORB | P | T_CHG, 0, {chg, xyz}, {O1}, {},
      [](Ctx& c) { return bite_pnucp(c.orb, c.ncharge, PD(CHG), PD(XYZ), DW(O1), OP); });
  add("bite_multipole", T_ORB | P | T_ORDER, 0, {org}, {O1}, {},
      [](Ctx& c) { return bite_multipole(c.orb, PD(ORG), c.order, DW(O1), OP); });
  add("bite_coulomb_2c", T_AUX | X, 0, {}, {O1}, {}, [](Ctx& c) { return bite_coulomb_2c(c.aux, DW(O1), OP); });
  add("bite_coulomb_2c_mixed", T_ORB | T_AUX | T_TWO | X, 0, {}, {O1}, {},
      [](Ctx& c) { return bite_coulomb_2c_mixed(c.orb, c.aux, DW(O1), OP); });
  add("bite_coulomb_3c", T_ORB | T_AUX | T_TWO | X, 0, {}, {O1}, {},
      [](Ctx& c) { return bite_coulomb_3c(c.orb, c.aux, DW(O1), OP); });
  add("bite_overlap_3c", T_ORB | T_AUX | T_TWO | P, 0, {}, {O1}, {},
      [](Ctx& c) { return bite_overlap_3c(c.orb, c.aux, DW(O1), OP); });
  add("bite_coulomb_4c", T_ORB | X, 0, {}, {O1}, {}, [](Ctx& c) { return bite_coulomb_4c(c.orb, DW(O1), OP); });
  add("bite_coulomb_3c_packed", T_ORB | T_AUX | T_TWO | X, 0, {}, {O1}, {},
      [](Ctx& c) { return bite_coulomb_3c_packed(c.orb, c.aux, DW(O1), OP); });
  add("bite_overlap_3c_packed", T_ORB | T_AUX | T_TWO | P, 0, {}, {O1}, {},
      [](Ctx& c) { return bite_overlap_3c_packed(c.orb, c.aux, DW(O1), OP); });
  add("bite_function_integrals", T_ORB, 0, {}, {O1}, {}, [](Ctx& c) { return bite_function_integrals(c.orb, DW(O1)); });

  // ---- pair lists
  add("bite_coulomb_3c_significant_pairs", T_NULLOUT | T_ORB | T_AUX | T_TWO | X, 0, {}, {OI}, {},
      [](Ctx& c) { return bite_coulomb_3c_significant_pairs(c.orb, c.aux, c.a[OI].iw(), c.a[OI].n() / 2, &c.npair_out, OP); });
  add("bite_overlap_3c_significant_pairs", T_NULLOUT | T_ORB | T_AUX | T_TWO | P, 0, {}, {OI}, {},
      [](Ctx& c) { return bite_overlap_3c_significant_pairs(c.orb, c.aux, c.a[OI].iw(), c.a[OI].n() / 2, &c.npair_out, OP); });
  add("bite_pair_blocks_size", T_ORB | T_AUX | T_TWO | T_NPAIR | T_PAIRS, 0, {pairs}, {}, {},
      [](Ctx& c) { return bite_pair_blocks_size(c.orb, c.aux, IP(PAIRS), c.npair, &c.nw); });
  add("bite_coulomb_3c_pairs", T_ORB | T_AUX | T_TWO | X | T_NPAIR | T_PAIRS, 0, {pairs}, {O1}, {},
      [](Ctx& c) { return bite_coulomb_3c_pairs(c.orb, c.aux, IP(PAIRS), c.npair, DW(O1), OP); });
  add("bite_overlap_3c_pairs", T_ORB | T_AUX | T_TWO | P | T_NPAIR | T_PAIRS, 0, {pairs}, {O1}, {},
      [](Ctx& c) { return bite_overlap_3c_pairs(c.orb, c.aux, IP(PAIRS), c.npair, DW(O1), OP); });

  // ---- grid
  add("bite_ao_values", T_ORB | P | T_NPTS | T_DERIV, 0, {pts}, {O1}, {},
      [](Ctx& c) { return bite_ao_values(c.orb, c.npts, PD(PTS), c.deriv, DW(O1), OP); });
  add("bite_ao_values_subset", T_ORB | P | T_NPTS | T_DERIV | T_SHELLS, 0, {pts, shells}, {O1}, {},
      [](Ctx& c) {
        return bite_ao_values_subset(c.orb, c.nshell_list, IP(SHELLS), c.npts, PD(PTS), c.deriv, DW(O1), OP);
      });
  add("bite_ao_shell_radii", T_THR | T_ORB | P | T_DERIV, 0, {}, {O1}, {},
      [](Ctx& c) { return bite_ao_shell_radii(c.orb, c.threshold, c.deriv, DW(O1), OP); });
  add("bite_point_potential", T_ORB | P | T_NPTS, 0, {pts}, {O1}, {},
      [](Ctx& c) { return bite_point_potential(c.orb, c.npts, PD(PTS), DW(O1), OP); });
  add("bite_point_potential_hessian", T_ORB | P | T_NPTS, 0, {pts}, {O1}, {},
      [](Ctx& c) { return bite_point_potential_hessian(c.orb, c.npts, PD(PTS), DW(O1), OP); });
  add("bite_contract_point_potential", T_ORB | P | T_NPTS, 0, {pts, Sp{F, 3 * N}}, {O1}, {},
      [](Ctx& c) { return bite_contract_point_potential(c.orb, c.npts, PD(PTS), DP(F), DW(O1), OP); });
  add("bite_contract_point_potential_multi", T_ORB | P | T_NPTS | T_NDENS, 0, {pts, Sp{F, 3 * N}}, {O1}, {},
      [](Ctx& c) { return bite_contract_point_potential_multi(c.orb, c.npts, PD(PTS), c.ndens, DP(F), DW(O1), OP); });
  add("bite_contract_point_potential_hessian", T_ORB | P | T_NPTS, 0, {pts, Sp{D, nn}}, {O1}, {},
      [](Ctx& c) { return bite_contract_point_potential_hessian(c.orb, c.npts, PD(PTS), DP(D), DW(O1), OP); });
  add("bite_point_potential_plan_evaluate", T_PLAN | P | T_NPTS, 0, {pts}, {O1}, {},
      [](Ctx& c) { return bite_point_potential_plan_evaluate(c.plan, c.npts, PD(PTS), DW(O1), OP); });
  add("bite_point_potential_plan_contract", T_PLAN | P | T_NPTS, 0, {pts, Sp{F, 3 * N}}, {O1}, {},
      [](Ctx& c) { return bite_point_potential_plan_contract(c.plan, c.npts, PD(PTS), DP(F), DW(O1), OP); });
  add("bite_point_potential_plan_contract_multi", T_PLAN | P | T_NPTS | T_NDENS, 0, {pts, Sp{F, 3 * N}}, {O1}, {},
      [](Ctx& c) {
        return bite_point_potential_plan_contract_multi(c.plan, c.npts, PD(PTS), c.ndens, DP(F), DW(O1), OP);
      });
  add("bite_point_potential_grid_create", T_PLAN | P | T_NPTS, 0, {pts, Sp{F, 3 * N, true}}, {}, {}, [](Ctx& c) {
    bite_point_potential_grid* gr = nullptr;
    const int st = bite_point_potential_grid_create(&gr, c.plan, c.npts, PD(PTS), DP(F), INT64_MAX, OP);
    bite_point_potential_grid_destroy(gr);
    return st;
  });
  add("bite_point_potential_grid_contract", T_GRID | P, 0, {Sp{F, 3 * N}}, {O1}, {},
      [](Ctx& c) { return bite_point_potential_grid_contract(c.grid, DP(F), DW(O1), OP); });
  add("bite_point_potential_grid_contract_multi", T_GRID | P | T_NDENS, 0, {Sp{F, 3 * N}}, {O1}, {},
      [](Ctx& c) { return bite_point_potential_grid_contract_multi(c.grid, c.ndens, DP(F), DW(O1), OP); });

  // ---- engines
  add("bite_engine_overlap", T_ENG | T_ORB | T_IDX, 2, {}, {O1}, {},
      [](Ctx& c) { return bite_engine_overlap(c.eng, c.orb, c.idx[0], c.orb, c.idx[1], DW(O1), &c.nw); });
  add("bite_engine_kinetic", T_ENG | T_ORB | T_IDX, 2, {}, {O1}, {},
      [](Ctx& c) { return bite_engine_kinetic(c.eng, c.orb, c.idx[0], c.orb, c.idx[1], DW(O1), &c.nw); });
  add("bite_engine_nuclear", T_ENG | T_ORB | T_IDX | T_CHG, 2, {chg, xyz}, {O1}, {},
      [](Ctx& c) {
        return bite_engine_nuclear(c.eng, c.orb, c.idx[0], c.orb, c.idx[1], c.ncharge, PD(CHG), PD(XYZ), DW(O1), &c.nw);
      });
  add("bite_engine_multipole", T_ENG | T_ORB | T_IDX | T_ORDER, 2, {org}, {O1}, {},
      [](Ctx& c) {
        return bite_engine_multipole(c.eng, c.orb, c.idx[0], c.orb, c.idx[1], PD(ORG), c.order, DW(O1), &c.nw);
      });
  add("bite_engine_coulomb_2c", T_ENG | T_ORB | T_IDX | T_ENGOMEGA, 2, {}, {O1}, {},
      [](Ctx& c) { return bite_engine_coulomb_2c(c.eng, c.orb, c.idx[0], c.orb, c.idx[1], c.omega, DW(O1), &c.nw); });
  add("bite_engine_coulomb_3c", T_ENG | T_ORB | T_AUX | T_TWO | T_IDX | T_ENGOMEGA, 3, {}, {O1}, {},
      [](Ctx& c) {
        return bite_engine_coulomb_3c(c.eng, c.orb, c.idx[0], c.orb, c.idx[1], c.aux, c.idx[2], c.omega, DW(O1), &c.nw);
      });
  add("bite_engine_overlap_3c", T_ENG | T_ORB | T_AUX | T_TWO | T_IDX, 3, {}, {O1}, {},
      [](Ctx& c) {
        return bite_engine_overlap_3c(c.eng, c.orb, c.idx[0], c.orb, c.idx[1], c.aux, c.idx[2], DW(O1), &c.nw);
      });
  add("bite_engine_coulomb_4c", T_ENG | T_ORB | T_IDX | T_ENGOMEGA, 4, {}, {O1}, {},
      [](Ctx& c) {
        return bite_engine_coulomb_4c(c.eng, c.orb, c.idx[0], c.orb, c.idx[1], c.orb, c.idx[2], c.orb, c.idx[3], c.omega,
                                      DW(O1), &c.nw);
      });
  add("bite_deriv_engine_overlap", T_DENG | T_ORB | T_IDX, 2, {}, {O1}, {},
      [](Ctx& c) { return bite_deriv_engine_overlap(c.deng, c.orb, c.idx[0], c.orb, c.idx[1], DW(O1), &c.nw); });
  add("bite_deriv_engine_kinetic", T_DENG | T_ORB | T_IDX, 2, {}, {O1}, {},
      [](Ctx& c) { return bite_deriv_engine_kinetic(c.deng, c.orb, c.idx[0], c.orb, c.idx[1], DW(O1), &c.nw); });
  add("bite_deriv_engine_nuclear", T_DENG | T_ORB | T_IDX | T_CHG, 2, {chg, xyz}, {O1}, {},
      [](Ctx& c) {
        return bite_deriv_engine_nuclear(c.deng, c.orb, c.idx[0], c.orb, c.idx[1], c.ncharge, PD(CHG), PD(XYZ), DW(O1),
                                         &c.nw);
      });
  add("bite_deriv_engine_nuclear_all", T_DENG | T_ORB | T_IDX | T_CHG, 2, {chg, xyz}, {O1}, {},
      [](Ctx& c) {
        return bite_deriv_engine_nuclear_all(c.deng, c.orb, c.idx[0], c.orb, c.idx[1], c.ncharge, PD(CHG), PD(XYZ),
                                             DW(O1), &c.nw);
      });
  add("bite_deriv_engine_multipole", T_DENG | T_ORB | T_IDX | T_ORDER, 2, {org}, {O1}, {},
      [](Ctx& c) {
        return bite_deriv_engine_multipole(c.deng, c.orb, c.idx[0], c.orb, c.idx[1], PD(ORG), c.order, DW(O1), &c.nw);
      });
  add("bite_deriv_engine_coulomb_2c", T_DENG | T_ORB | T_IDX | T_ENGOMEGA, 2, {}, {O1}, {},
      [](Ctx& c) {
        return bite_deriv_engine_coulomb_2c(c.deng, c.orb, c.idx[0], c.orb, c.idx[1], c.omega, DW(O1), &c.nw);
      });
  add("bite_deriv_engine_coulomb_3c", T_DENG | T_ORB | T_AUX | T_TWO | T_IDX | T_ENGOMEGA, 3, {}, {O1}, {},
      [](Ctx& c) {
        return bite_deriv_engine_coulomb_3c(c.deng, c.orb, c.idx[0], c.orb, c.idx[1], c.aux, c.idx[2], c.omega, DW(O1),
                                            &c.nw);
      });
  add("bite_deriv_engine_overlap_3c", T_DENG | T_ORB | T_AUX | T_TWO | T_IDX, 3, {}, {O1}, {},
      [](Ctx& c) {
        return bite_deriv_engine_overlap_3c(c.deng, c.orb, c.idx[0], c.orb, c.idx[1], c.aux, c.idx[2], DW(O1), &c.nw);
      });
  add("bite_deriv_engine_coulomb_4c", T_DENG | T_ORB | T_IDX | T_ENGOMEGA, 4, {}, {O1}, {},
      [](Ctx& c) {
        return bite_deriv_engine_coulomb_4c(c.deng, c.orb, c.idx[0], c.orb, c.idx[1], c.orb, c.idx[2], c.orb, c.idx[3],
                                            c.omega, DW(O1), &c.nw);
      });

  // ---- first derivatives, whole tensors
  add("bite_overlap_deriv", T_ORB | P, 0, {}, {O1}, {}, [](Ctx& c) { return bite_overlap_deriv(c.orb, DW(O1), OP); });
  add("bite_kinetic_deriv", T_ORB | P, 0, {}, {O1}, {}, [](Ctx& c) { return bite_kinetic_deriv(c.orb, DW(O1), OP); });
  add("bite_nuclear_deriv", T_ORB | P | T_CHG, 0, {chg, xyz}, {O1}, {},
      [](Ctx& c) { return bite_nuclear_deriv(c.orb, c.ncharge, PD(CHG), PD(XYZ), DW(O1), OP); });
  add("bite_nuclear_charge_deriv", T_ORB | P | T_CHG, 0, {chg, xyz, Sp{D, nn}}, {O1}, {},
      [](Ctx& c) { return bite_nuclear_charge_deriv(c.orb, c.ncharge, PD(CHG), PD(XYZ), DP(D), DW(O1), OP); });
  add("bite_multipole_deriv", T_ORB | P | T_ORDER, 0, {org}, {O1}, {},
      [](Ctx& c) { return bite_multipole_deriv(c.orb, PD(ORG), c.order, DW(O1), OP); });
  add("bite_coulomb_2c_deriv", T_AUX | X, 0, {}, {O1}, {}, [](Ctx& c) { return bite_coulomb_2c_deriv(c.aux, DW(O1), OP); });
  add("bite_coulomb_3c_deriv_orb", T_ORB | T_AUX | T_TWO | X, 0, {}, {O1}, {},
      [](Ctx& c) { return bite_coulomb_3c_deriv_orb(c.orb, c.aux, DW(O1), OP); });
  add("bite_coulomb_3c_deriv_aux", T_ORB | T_AUX | T_TWO | X, 0, {}, {O1}, {},
      [](Ctx& c) { return bite_coulomb_3c_deriv_aux(c.orb, c.aux, DW(O1), OP); });
  add("bite_overlap_3c_deriv_orb", T_ORB | T_AUX | T_TWO | P, 0, {}, {O1}, {},
      [](Ctx& c) { return bite_overlap_3c_deriv_orb(c.orb, c.aux, DW(O1), OP); });
  add("bite_overlap_3c_deriv_aux", T_ORB | T_AUX | T_TWO | P, 0, {}, {O1}, {},
      [](Ctx& c) { return bite_overlap_3c_deriv_aux(c.orb, c.aux, DW(O1), OP); });
  add("bite_coulomb_4c_deriv", T_ORB | X, 0, {}, {O1}, {}, [](Ctx& c) { return bite_coulomb_4c_deriv(c.orb, DW(O1), OP); });

  // ---- gradients and Hessians
  const unsigned G1 = T_ORB | P | T_ATOM;
  add("bite_overlap_gradient", G1, 0, {sao, Sp{W, nn}}, {O1}, {},
      [](Ctx& c) { return bite_overlap_gradient(c.orb, IP(SAO), c.natom, DP(W), DW(O1), OP); });
  add("bite_kinetic_gradient", G1, 0, {sao, Sp{D, nn}}, {O1}, {},
      [](Ctx& c) { return bite_kinetic_gradient(c.orb, IP(SAO), c.natom, DP(D), DW(O1), OP); });
  add("bite_nuclear_gradient", G1 | T_CHG, 0, {sao, chg, xyz, catom, Sp{D, nn}}, {O1}, {},
      [](Ctx& c) {
        return bite_nuclear_gradient(c.orb, IP(SAO), c.natom, c.ncharge, PD(CHG), PD(XYZ), IP(CATOM), DP(D), DW(O1), OP);
      });
  add("bite_pnucp_gradient", G1 | T_CHG, 0, {sao, chg, xyz, catom, Sp{D, nn}}, {O1}, {},
      [](Ctx& c) {
        return bite_pnucp_gradient(c.orb, IP(SAO), c.natom, c.ncharge, PD(CHG), PD(XYZ), IP(CATOM), DP(D), DW(O1), OP);
      });
  add("bite_coulomb_3c_gradient", T_ORB | T_AUX | T_TWO | X | T_ATOM, 0, {sao, saa, Sp{D, nn}, Sp{C, M}}, {O1}, {},
      [](Ctx& c) {
        return bite_coulomb_3c_gradient(c.orb, IP(SAO), c.aux, IP(SAA), c.natom, DP(D), DP(C), DW(O1), OP);
      });
  add("bite_coulomb_2c_gradient", T_AUX | X | T_ATOM, 0, {saa, Sp{C, M}, Sp{C2, M}}, {O1}, {},
      [](Ctx& c) { return bite_coulomb_2c_gradient(c.aux, IP(SAA), c.natom, DP(C), DP(C2), DW(O1), OP); });
  add("bite_coulomb_2c_hessian", T_AUX | X | T_ATOM, 0, {saa, Sp{C, M}, Sp{C2, M}}, {O1}, {},
      [](Ctx& c) { return bite_coulomb_2c_hessian(c.aux, IP(SAA), c.natom, DP(C), DP(C2), DW(O1), OP); });
  add("bite_coulomb_3c_hessian", T_ORB | T_AUX | T_TWO | X | T_ATOM, 0, {sao, saa, Sp{D, nn}, Sp{C, M}}, {O1}, {},
      [](Ctx& c) {
        return bite_coulomb_3c_hessian(c.orb, IP(SAO), c.aux, IP(SAA), c.natom, DP(D), DP(C), DW(O1), OP);
      });
  add("bite_coulomb_2c_hessian_general", T_AUX | X | T_ATOM, 0, {saa, Sp{GAM, M * M}}, {O1}, {},
      [](Ctx& c) { return bite_coulomb_2c_hessian_general(c.aux, IP(SAA), c.natom, DP(GAM), DW(O1), OP); });
  add("bite_coulomb_3c_hessian_general", T_ORB | T_AUX | T_TWO | X | T_ATOM, 0, {sao, saa, Sp{GAM, N * N * M}}, {O1}, {},
      [](Ctx& c) {
        return bite_coulomb_3c_hessian_general(c.orb, IP(SAO), c.aux, IP(SAA), c.natom, DP(GAM), DW(O1), OP);
      });
  add("bite_coulomb_3c_hessian_lowrank", T_ORB | T_AUX | T_TWO | X | T_ATOM | T_RANK, 0,
      {sao, saa, Sp{A, N * 2}, Sp{Bv, N * 2}, Sp{C, M * 2}}, {O1}, {},
      [](Ctx& c) {
        return bite_coulomb_3c_hessian_lowrank(c.orb, IP(SAO), c.aux, IP(SAA), c.natom, DP(A), DP(Bv), DP(C), c.rank,
                                               DW(O1), OP);
      });
  add("bite_overlap_hessian", G1, 0, {sao, Sp{W, nn}}, {O1}, {},
      [](Ctx& c) { return bite_overlap_hessian(c.orb, IP(SAO), c.natom, DP(W), DW(O1), OP); });
  add("bite_kinetic_hessian", G1, 0, {sao, Sp{D, nn}}, {O1}, {},
      [](Ctx& c) { return bite_kinetic_hessian(c.orb, IP(SAO), c.natom, DP(D), DW(O1), OP); });
  add("bite_nuclear_hessian", G1 | T_CHG, 0, {sao, chg, xyz, catom, Sp{D, nn}}, {O1}, {},
      [](Ctx& c) {
        return bite_nuclear_hessian(c.orb, IP(SAO), c.natom, c.ncharge, PD(CHG), PD(XYZ), IP(CATOM), DP(D), DW(O1), OP);
      });
  add("bite_multipole_hessian", G1 | T_ORDER, 0, {sao, org, Sp{D, nn}}, {O1}, {},
      [](Ctx& c) {
        return bite_multipole_hessian(c.orb, IP(SAO), c.natom, PD(ORG), c.order, DP(D), DW(O1), OP);
      });
  add("bite_nuclear_deriv_atoms", G1 | T_CHG | T_LIST, 0, {sao, chg, xyz, catom, atoms}, {O1}, {},
      [](Ctx& c) {
        return bite_nuclear_deriv_atoms(c.orb, IP(SAO), c.natom, c.ncharge, PD(CHG), PD(XYZ), IP(CATOM), IP(ATOMS),
                                        c.nlist, DW(O1), OP);
      });
  add("bite_pnucp_deriv_atoms", G1 | T_CHG | T_LIST, 0, {sao, chg, xyz, catom, atoms}, {O1}, {},
      [](Ctx& c) {
        return bite_pnucp_deriv_atoms(c.orb, IP(SAO), c.natom, c.ncharge, PD(CHG), PD(XYZ), IP(CATOM), IP(ATOMS),
                                      c.nlist, DW(O1), OP);
      });
  add("bite_multipole_deriv_atoms", G1 | T_ORDER | T_LIST, 0, {sao, org, atoms}, {O1}, {},
      [](Ctx& c) {
        return bite_multipole_deriv_atoms(c.orb, IP(SAO), c.natom, PD(ORG), c.order, IP(ATOMS), c.nlist, DW(O1), OP);
      });
  const unsigned G4 = T_ORB | X | T_ATOM | T_NDENS | T_BUF;
  add("bite_coulomb_4c_deriv_jk", G4 | T_LIST, 0, {sao, Sp{D, nn}, atoms}, {}, {O1, O2},
      [](Ctx& c) {
        return bite_coulomb_4c_deriv_jk(c.orb, IP(SAO), c.natom, c.ndens, DP(D), IP(ATOMS), c.nlist, DW(O1), DW(O2), OP);
      });
  add("bite_coulomb_4c_gradient", G4, 0, {sao, Sp{D, nn}, Sp{Bv, nn}, Sp{C, 1, true}, Sp{C2, 1, true}}, {O1}, {},
      [](Ctx& c) {
        return bite_coulomb_4c_gradient(c.orb, IP(SAO), c.natom, c.nterm, DP(D), DP(Bv), DP(C), DP(C2), DW(O1), OP);
      });
  add("bite_coulomb_4c_hessian", G4, 0, {sao, Sp{D, nn}, Sp{Bv, nn}, Sp{C, 1, true}, Sp{C2, 1, true}}, {O1}, {},
      [](Ctx& c) {
        return bite_coulomb_4c_hessian(c.orb, IP(SAO), c.natom, c.nterm, DP(D), DP(Bv), DP(C), DP(C2), DW(O1), OP);
      });
  const unsigned G3 = T_ORB | T_AUX | T_TWO | X | T_ATOM | T_LIST;
  add("bite_coulomb_3c_deriv_atoms_density", G3 | T_NDENS, 0, {sao, saa, Sp{D, nn}, atoms}, {O1}, {},
      [](Ctx& c) {
        return bite_coulomb_3c_deriv_atoms_density(c.orb, IP(SAO), c.aux, IP(SAA), c.natom, c.ndens, DP(D), IP(ATOMS),
                                                   c.nlist, DW(O1), OP);
      });
  add("bite_coulomb_3c_deriv_atoms_coefficients", G3 | T_NDENS, 0, {sao, saa, Sp{C, M}, atoms}, {O1}, {},
      [](Ctx& c) {
        return bite_coulomb_3c_deriv_atoms_coefficients(c.orb, IP(SAO), c.aux, IP(SAA), c.natom, c.nvec, DP(C),
                                                        IP(ATOMS), c.nlist, DW(O1), OP);
      });
  add("bite_coulomb_2c_deriv_atoms", T_AUX | X | T_ATOM | T_LIST | T_NDENS, 0, {saa, Sp{C, M}, atoms}, {O1}, {},
      [](Ctx& c) {
        return bite_coulomb_2c_deriv_atoms(c.aux, IP(SAA), c.natom, c.nvec, DP(C), IP(ATOMS), c.nlist, DW(O1), OP);
      });
  add("bite_coulomb_3c_deriv_atoms_mo", G3 | T_NMO | T_BUF, 0, {sao, saa, Sp{C, N * 3}, Sp{C2, N * 2}, atoms}, {O1}, {},
      [](Ctx& c) {
        return bite_coulomb_3c_deriv_atoms_mo(c.orb, IP(SAO), c.aux, IP(SAA), c.natom, PD(C), c.nmo1,
                                              c.a[C].n(), PD(C2), c.nmo2, c.a[C2].n(), IP(ATOMS), c.nlist, DW(O1), OP);
      });
  add("bite_coulomb_3c_deriv_atoms_half", G3 | T_NMO | T_BUF, 0, {sao, saa, Sp{C2, N * 2}, atoms}, {O1}, {},
      [](Ctx& c) {
        return bite_coulomb_3c_deriv_atoms_half(c.orb, IP(SAO), c.aux, IP(SAA), c.natom, PD(C2), c.nmo2, c.a[C2].n(),
                                                IP(ATOMS), c.nlist, DW(O1), OP);
      });

  // ---- contracted drivers
  add("bite_contract_3c_density", T_ORB | T_AUX | T_TWO | X | T_NDENS, 0, {Sp{D, nn}}, {GAM}, {},
      [](Ctx& c) { return bite_contract_3c_density(c.orb, c.aux, c.metric, c.ndens, DP(D), DW(GAM), OP); });
  add("bite_contract_3c_coefficients", T_ORB | T_AUX | T_TWO | X | T_NDENS, 0, {Sp{C, M}}, {O1}, {},
      [](Ctx& c) { return bite_contract_3c_coefficients(c.orb, c.aux, c.metric, c.nvec, DP(C), DW(O1), OP); });
  add("bite_fit_density", T_ORB | T_AUX | T_TWO | X | T_NDENS, 0, {Sp{D, nn}}, {C}, {},
      [](Ctx& c) {
        bite_fit_options fo;
        bite_fit_options_init(&fo);
        if (c.O()) fo.exec = *c.O();
        return bite_fit_density(c.orb, c.aux, c.ndens, DP(D), DW(C), nullptr, 0, c.opts_null ? nullptr : &fo);
      });
  add("bite_coulomb_matrix_ri", T_ORB | T_AUX | T_TWO | X | T_NDENS, 0, {Sp{D, nn}}, {O1}, {},
      [](Ctx& c) { return bite_coulomb_matrix_ri(c.orb, c.aux, c.ndens, DP(D), DW(O1), OP); });
  add("bite_build_jk", T_ORB | X | T_NDENS | T_BUF, 0, {Sp{D, nn}}, {}, {O1, O2},
      [](Ctx& c) { return bite_build_jk(c.orb, c.ndens, DP(D), DW(O1), DW(O2), OP); });
  add("bite_fitter_fit", T_FIT | T_ORB | T_NDENS, 0, {Sp{D, nn}}, {C}, {},
      [](Ctx& c) { return bite_fitter_fit(c.fit, c.orb, c.ndens, DP(D), DW(C), nullptr, 0); });
  add("bite_fitter_solve", T_FIT | T_NDENS, 0, {Sp{GAM, M}}, {C}, {},
      [](Ctx& c) { return bite_fitter_solve(c.fit, c.nvec, DP(GAM), nullptr, 0, DW(C), nullptr, 0); });
  add("bite_fitter_coulomb_matrix", T_FIT | T_ORB | T_NDENS, 0, {Sp{D, nn}}, {O1}, {},
      [](Ctx& c) { return bite_fitter_coulomb_matrix(c.fit, c.orb, c.ndens, DP(D), DW(O1)); });
  add("bite_fitter_b_tensor_packed", T_FIT | T_ORB, 0, {}, {O1}, {},
      [](Ctx& c) { return bite_fitter_b_tensor_packed(c.fit, c.orb, DW(O1)); });
  add("bite_fitter_b_tensor_pairs", T_FIT | T_ORB | T_NPAIR | T_PAIRS, 0, {pairs}, {O1}, {},
      [](Ctx& c) { return bite_fitter_b_tensor_pairs(c.fit, c.orb, IP(PAIRS), c.npair, DW(O1)); });
  add("bite_fitter_b_tensor_pairs_range", T_FIT | T_ORB | T_NPAIR | T_PAIRS | T_QRANGE, 0, {pairs}, {O1}, {},
      [](Ctx& c) { return bite_fitter_b_tensor_pairs_range(c.fit, c.orb, IP(PAIRS), c.npair, c.q0, c.q1, DW(O1)); });
  add("bite_stored_jk_contract", T_STORED | T_OPTS | T_NDENS, 0, {Sp{D, nn}}, {}, {O1, O2},
      [](Ctx& c) { return bite_stored_jk_contract(c.stored, c.ndens, DP(D), DW(O1), DW(O2), 0, OP); });
  (void)ndat;
  return r;
}

// one call with exact sizes: valid status, a message on failure, nothing else is asserted
void probe_row(const Row& r, std::map<std::string, int>& tally) {
  Ctx c;
  init_ctx(r, c, nullptr);
  wd().ticks++;
  wd().what = r.name;
  const int st = r.call(c);
  stats().calls++;
  if (st < 0 || st > BITE_ERR_INTERNAL) fail_row(std::string(r.name) + ": invalid status " + std::to_string(st));
  if (st != 0 && !*bite_last_error()) fail_row(std::string(r.name) + ": failure without message");
  tally[r.name] = st;
  if (st != 0 && std::getenv("BITE_ROB_VERBOSE")) std::fprintf(stderr, "probe %s: %d %s\n", r.name, st, bite_last_error());
}

TEST_CASE("robustness: C API table, one row per function") {
  const Watched watched("C API table, one row per function");
  H();
  use_default();
  {
    const auto table = rows();
    for (const Row& row : table) run_row(row);
    MESSAGE("default bases: rows " << table.size() << ", calls " << stats().calls << ", rejected " << stats().rejects);
  }
  for (int l : {8, 9, 10}) {  // l = 8 (all derivatives and Hessians allowed) and above: an error status or a result, nothing else
    Alt a;
    REQUIRE(a.make(l, 1, l, 2));
    a.use(std::size_t{1} << 22);
    std::map<std::string, int> tally;
    const auto table = rows();
    for (const Row& row : table) probe_row(row, tally);
    int ok = 0, rej = 0;
    for (auto& kv : tally) (kv.second == 0 ? ok : rej)++;
    MESSAGE("l = " << l << ": " << ok << " functions computed, " << rej << " rejected");
  }
  use_default();
  report_failures("C API table");
}


// ---------------------------------------------------------------------------------------------------------------
// 2. bite_basis_create
struct BRow {
  const char* name;
  std::function<void(BArgs&)> mut;
  Exp e;
};

// whatever was created must survive a few drivers (non-finite input propagates, never crashes)
void exercise_basis(const char* name, bite_basis* b) {
  std::vector<double> out(CAP);
  bite_exec_options o;
  bite_exec_options_init(&o);
  o.nthreads = 1;
  int64_t nbf = 0;
  bite_basis_nbf(b, &nbf);
  if (nbf > 40) return;
  const int s1 = bite_overlap(b, out.data(), static_cast<int64_t>(out.size()), &o);
  const int s2 = bite_kinetic(b, out.data(), static_cast<int64_t>(out.size()), &o);
  const int s3 = bite_coulomb_2c(b, out.data(), static_cast<int64_t>(out.size()), &o);
  const int s4 = bite_coulomb_4c(b, out.data(), static_cast<int64_t>(out.size()), &o);
  for (int s : {s1, s2, s3, s4})
    if (s < 0 || s > 5) fail_row(std::string(name) + ": invalid status from a driver on the created basis");
}

TEST_CASE("robustness: bite_basis_create, one row per bad input") {
  const Watched watched("bite_basis_create, one row per bad input");
  H();
  const double mx0 = max_exponent(0), mx2 = max_exponent(2);
  const std::vector<BRow> t = {
      {"valid", [](BArgs&) {}, ANY},
      {"nshell -1", [](BArgs& a) { a.nshell = -1; }, REJECT},
      {"nshell INT64_MIN", [](BArgs& a) { a.nshell = kMin; }, REJECT},
      {"nshell 0, exponents given", [](BArgs& a) { a.nshell = 0; }, REJECT},
      {"nshell 4 of 5 shells' arrays", [](BArgs& a) { a.nshell = 4; }, REJECT},
      {"l = -1", [](BArgs& a) { a.l[1] = -1; }, REJECT},
      {"l = 11", [](BArgs& a) { a.l[1] = 11; }, REJECT},
      {"l = INT_MAX", [](BArgs& a) { a.l[0] = INT_MAX; }, REJECT},
      {"l = INT_MIN", [](BArgs& a) { a.l[0] = INT_MIN; }, REJECT},
      {"l = 10", [](BArgs& a) { a.l[1] = 10; }, ANY},
      {"nprim 0", [](BArgs& a) { a.nprim[2] = 0; }, REJECT},
      {"nprim -1", [](BArgs& a) { a.nprim[2] = -1; }, REJECT},
      {"nprim INT_MIN", [](BArgs& a) { a.nprim[2] = INT_MIN; }, REJECT},
      {"nprim INT_MAX", [](BArgs& a) { a.nprim[2] = INT_MAX; }, REJECT},
      {"nprim sum overflow", [](BArgs& a) { a.nprim = {INT_MAX, INT_MAX, INT_MAX, INT_MAX, INT_MAX}; }, REJECT},
      {"ncontr 0", [](BArgs& a) { a.ncontr[2] = 0; }, REJECT},
      {"ncontr -1", [](BArgs& a) { a.ncontr[2] = -1; }, REJECT},
      {"ncontr INT_MAX", [](BArgs& a) { a.ncontr[2] = INT_MAX; }, REJECT},
      {"ncontr INT_MIN", [](BArgs& a) { a.ncontr[0] = INT_MIN; }, REJECT},
      {"nprim * ncontr overflow", [](BArgs& a) { a.nprim[0] = INT_MAX; a.ncontr[0] = INT_MAX; }, REJECT},
      {"exponent 0", [](BArgs& a) { a.exps[2] = 0.0; }, REJECT},
      {"exponent -0", [](BArgs& a) { a.exps[2] = -0.0; }, REJECT},
      {"exponent negative", [](BArgs& a) { a.exps[2] = -1.0; }, REJECT},
      {"exponent NaN", [](BArgs& a) { a.exps[2] = kNaN; }, REJECT},
      {"exponent inf", [](BArgs& a) { a.exps[2] = kInf; }, REJECT},
      {"exponent -inf", [](BArgs& a) { a.exps[2] = -kInf; }, REJECT},
      {"exponent 1e300", [](BArgs& a) { a.exps[0] = 1e300; }, REJECT},
      {"exponent above max_exponent(0)", [mx0](BArgs& a) { a.exps[0] = mx0 * 1.0000001; }, REJECT},
      {"exponent above max_exponent(2)", [mx2](BArgs& a) { a.exps[3] = mx2 * 1.0000001; }, REJECT},
      {"exponent at max_exponent(0)", [mx0](BArgs& a) { a.exps[0] = mx0; }, ANY},
      {"exponent denormal", [](BArgs& a) { a.exps[2] = 1e-320; }, ANY},
      {"exponent DBL_MIN", [](BArgs& a) { a.exps[2] = std::numeric_limits<double>::min(); }, ANY},
      {"exponent 1e-300", [](BArgs& a) { a.exps[2] = 1e-300; }, ANY},
      {"coefficient NaN", [](BArgs& a) { a.coefs[2] = kNaN; }, ANY},
      {"coefficient inf", [](BArgs& a) { a.coefs[2] = kInf; }, ANY},
      {"coefficient 1e300", [](BArgs& a) { a.coefs[0] = 1e300; }, ANY},
      {"all coefficients zero (unit norm)", [](BArgs& a) { std::fill(a.coefs.begin(), a.coefs.end(), 0.0); }, REJECT},
      {"all coefficients zero (raw)", [](BArgs& a) { std::fill(a.coefs.begin(), a.coefs.end(), 0.0); a.norm = BITE_NORM_RAW; }, ANY},
      {"centre NaN", [](BArgs& a) { a.centers[1] = kNaN; }, ANY},
      {"centre inf", [](BArgs& a) { a.centers[4] = kInf; }, ANY},
      {"centre 1e300", [](BArgs& a) { a.centers[4] = 1e300; }, ANY},
      {"nexponents + 1", [](BArgs& a) { a.nexps += 1; }, REJECT},
      {"nexponents - 1", [](BArgs& a) { a.nexps -= 1; }, REJECT},
      {"nexponents -1", [](BArgs& a) { a.nexps = -1; }, REJECT},
      {"nexponents INT64_MAX", [](BArgs& a) { a.nexps = kMax; }, REJECT},
      {"nexponents INT64_MIN", [](BArgs& a) { a.nexps = kMin; }, REJECT},
      {"ncoefficients + 1", [](BArgs& a) { a.ncoefs += 1; }, REJECT},
      {"ncoefficients - 1", [](BArgs& a) { a.ncoefs -= 1; }, REJECT},
      {"ncoefficients -1", [](BArgs& a) { a.ncoefs = -1; }, REJECT},
      {"ncoefficients INT64_MAX", [](BArgs& a) { a.ncoefs = kMax; }, REJECT},
      {"ncoefficients 0", [](BArgs& a) { a.ncoefs = 0; }, REJECT},
      {"normalization -1", [](BArgs& a) { a.norm = -1; }, REJECT},
      {"normalization 3", [](BArgs& a) { a.norm = 3; }, REJECT},
      {"normalization INT_MAX", [](BArgs& a) { a.norm = INT_MAX; }, REJECT},
      {"normalization primitive", [](BArgs& a) { a.norm = BITE_NORM_PRIMITIVE; }, ANY},
      {"spherical 2", [](BArgs& a) { a.spherical = 2; }, ANY},
      {"spherical -1", [](BArgs& a) { a.spherical = -1; }, ANY},
      {"duplicate shells", [](BArgs& a) {
         a.l = {0, 0, 0, 0, 0};
         a.centers.assign(15, 0.0);
         a.nprim = {1, 1, 1, 1, 1};
         a.exps = {1, 1, 1, 1, 1};
         a.coefs = {1, 1, 1, 1, 1};
         a.nexps = a.ncoefs = 5;
       }, ANY},
      {"many contracted functions in one shell", [](BArgs& a) {
         a.l = {0};
         a.centers = {0, 0, 0};
         a.nprim = {1};
         a.ncontr = {5000};
         a.exps = {1.0};
         a.coefs.assign(5000, 1.0);
         a.nshell = 1;
         a.nexps = 1;
         a.ncoefs = 5000;
       }, ANY},
  };
  for (const BRow& row : t) {
    wd().ticks++;
    wd().what = row.name;
    BArgs a;
    row.mut(a);
    bite_basis* b = nullptr;
    const int st = a.call(&b);
    if (st < 0 || st > 5) fail_row(std::string("basis_create [") + row.name + "]: invalid status");
    if (st != 0 && (!bite_last_error() || !*bite_last_error()))
      fail_row(std::string("basis_create [") + row.name + "]: failure without message");
    if (st != 0 && b != nullptr) fail_row(std::string("basis_create [") + row.name + "]: *out not NULL on failure");
    if (row.e == REJECT && st != BITE_ERR_INVALID_ARGUMENT)
      fail_row(std::string("basis_create [") + row.name + "]: status " + std::to_string(st) + ", expected 1");
    if (st == 0) exercise_basis(row.name, b);
    bite_basis_destroy(b);
  }
  {  // NULL pointers and the empty basis
    BArgs a;
    bite_basis* b = reinterpret_cast<bite_basis*>(0x1);
    auto chk = [&](const char* nm, int st) {
      if (st != BITE_ERR_INVALID_ARGUMENT) fail_row(std::string("basis_create NULL [") + nm + "]: status " + std::to_string(st));
    };
    chk("out", bite_basis_create(nullptr, a.nshell, a.l.data(), a.centers.data(), a.nprim.data(), a.ncontr.data(), a.exps.data(), a.nexps, a.coefs.data(), a.ncoefs, 1, 0));
    chk("l", bite_basis_create(&b, a.nshell, nullptr, a.centers.data(), a.nprim.data(), a.ncontr.data(), a.exps.data(), a.nexps, a.coefs.data(), a.ncoefs, 1, 0));
    if (b) fail_row("basis_create NULL l: *out not reset");
    chk("centers", bite_basis_create(&b, a.nshell, a.l.data(), nullptr, a.nprim.data(), a.ncontr.data(), a.exps.data(), a.nexps, a.coefs.data(), a.ncoefs, 1, 0));
    chk("nprim", bite_basis_create(&b, a.nshell, a.l.data(), a.centers.data(), nullptr, a.ncontr.data(), a.exps.data(), a.nexps, a.coefs.data(), a.ncoefs, 1, 0));
    chk("ncontr", bite_basis_create(&b, a.nshell, a.l.data(), a.centers.data(), a.nprim.data(), nullptr, a.exps.data(), a.nexps, a.coefs.data(), a.ncoefs, 1, 0));
    chk("exps", bite_basis_create(&b, a.nshell, a.l.data(), a.centers.data(), a.nprim.data(), a.ncontr.data(), nullptr, a.nexps, a.coefs.data(), a.ncoefs, 1, 0));
    chk("coefs", bite_basis_create(&b, a.nshell, a.l.data(), a.centers.data(), a.nprim.data(), a.ncontr.data(), a.exps.data(), a.nexps, nullptr, a.ncoefs, 1, 0));
    bite_basis* e = nullptr;
    const int st = bite_basis_create(&e, 0, nullptr, nullptr, nullptr, nullptr, nullptr, 0, nullptr, 0, 1, 0);
    if (st != 0) {
      fail_row(std::string("basis_create empty with NULL arrays: ") + bite_last_error());
    } else {
      std::vector<double> out(4);
      int64_t nbf = -1;
      bite_basis_nbf(e, &nbf);
      if (nbf != 0) fail_row("empty basis nbf != 0");
      bite_exec_options o;
      bite_exec_options_init(&o);
      using Fn = int (*)(const bite_basis*, double*, int64_t, const bite_exec_options*);
      const Fn fs[] = {bite_overlap, bite_kinetic, bite_coulomb_2c, bite_coulomb_4c};
      for (Fn f : fs) {
        if (f(e, out.data(), 4, &o) != 0) fail_row(std::string("driver on the empty basis: ") + bite_last_error());
        if (f(e, nullptr, 0, &o) != 0) fail_row(std::string("driver on the empty basis, nout 0: ") + bite_last_error());
      }
    }
    bite_basis_destroy(e);
    int64_t v = 0;
    int l = 0, sp = 0;
    if (bite_basis_nbf(nullptr, &v) == 0) fail_row("bite_basis_nbf(NULL) accepted");
    if (bite_basis_nshell(H().orb, nullptr) == 0) fail_row("bite_basis_nshell(out NULL) accepted");
    if (bite_basis_is_spherical(nullptr, &sp) == 0) fail_row("is_spherical(NULL) accepted");
    for (int64_t i : {int64_t{-1}, NSH, kMax, kMin}) {
      if (bite_basis_shell_offset(H().orb, i, &v) == 0) fail_row("shell_offset out of range accepted");
      if (bite_basis_shell_size(H().orb, i, &v) == 0) fail_row("shell_size out of range accepted");
      if (bite_basis_shell_l(H().orb, i, &l) == 0) fail_row("shell_l out of range accepted");
    }
    int64_t nc = 0;
    for (int o : {-1, 5, INT_MAX, INT_MIN})
      if (bite_multipole_ncomp(o, &nc) == 0) fail_row("multipole_ncomp bad order accepted");
    if (bite_basis_destroy(nullptr) != 0) fail_row("destroy(NULL) must return 0");
  }
  {  // sizes beyond the supported range: a status, not a crash or an allocation of petabytes
    bite_basis* big = nullptr;
    const int64_t ns = 70000;
    std::vector<int> l(ns, 0), np(ns, 1), nc(ns, 1);
    std::vector<double> ctr(3 * ns, 0.0), ex(ns, 1.0), co(ns, 1.0);
    for (int64_t i = 0; i < ns; ++i) ctr[3 * i] = 0.01 * static_cast<double>(i % 1000);
    REQUIRE(bite_basis_create(&big, ns, l.data(), ctr.data(), np.data(), nc.data(), ex.data(), ns, co.data(), ns, 1, 0) == 0);
    std::vector<double> out(4);
    const int s1 = bite_coulomb_4c(big, out.data(), 4, nullptr);
    const int s2 = bite_overlap(big, out.data(), 4, nullptr);
    const int s3 = bite_coulomb_3c(big, big, out.data(), 4, nullptr);
    for (int st : {s1, s2, s3})
      if (st != BITE_ERR_BUFFER_TOO_SMALL && st != BITE_ERR_INVALID_ARGUMENT)
        fail_row("70000-function basis, tiny output: status " + std::to_string(st));
    bite_basis_destroy(big);
  }
  report_failures("basis_create");
}

// ---------------------------------------------------------------------------------------------------------------
// 3. C++ API: exception types
template <class E, class F>
void expect_throw(const char* name, F&& f) {
  wd().ticks++;
  wd().what = name;
  try {
    f();
    fail_row(std::string(name) + ": no exception, expected " + typeid(E).name());
  } catch (const E&) {
  } catch (const std::exception& e) {
    fail_row(std::string(name) + ": wrong exception type (" + typeid(e).name() + "): " + e.what());
  } catch (...) {
    fail_row(std::string(name) + ": non-std exception");
  }
}
template <class F>
void expect_ok(const char* name, F&& f) {
  wd().ticks++;
  wd().what = name;
  try {
    f();
  } catch (const std::exception& e) {
    fail_row(std::string(name) + ": unexpected " + typeid(e).name() + ": " + e.what());
  }
}
// either returns or throws a std exception of a documented kind; never crashes
template <class F>
void expect_no_crash(const char* name, F&& f) {
  wd().ticks++;
  wd().what = name;
  try {
    f();
  } catch (const std::invalid_argument&) {
  } catch (const std::length_error&) {
  } catch (const std::runtime_error&) {
  } catch (const std::out_of_range&) {
  } catch (const std::bad_alloc&) {
  } catch (const std::exception& e) {
    fail_row(std::string(name) + ": undocumented exception type " + typeid(e).name() + ": " + e.what());
  }
}

Shell sh(int l, double a, std::array<double, 3> c = {0, 0, 0}, int atom = 0) {
  Shell s;
  s.l = l;
  s.center = c;
  s.exponents = {a};
  s.coefficients = {1.0};
  s.atom = atom;
  return s;
}
Basis cb(std::vector<Shell> s, Angular a = Angular::Spherical) { return Basis(std::move(s), a); }
Basis orb_basis() {
  return cb({sh(0, 3.0), sh(1, 0.8), sh(2, 0.5), sh(0, 1.2, {0, 0, 1.4}, 1), sh(1, 0.4, {0, 0, 1.4}, 1)});
}
Basis aux_basis() {
  return cb({sh(0, 4.0), sh(1, 1.0), sh(2, 0.7), sh(0, 2.0, {0, 0, 1.4}, 1), sh(1, 0.6, {0, 0, 1.4}, 1)});
}

TEST_CASE("robustness: C++ API, exception types") {
  const Watched watched("C++ API, exception types");
  using IA = std::invalid_argument;
  ExecOptions one;
  one.nthreads = 1;
  const Basis orb = orb_basis(), aux = aux_basis();
  const Basis orb_cart = cb({sh(0, 3.0), sh(1, 0.8)}, Angular::Cartesian);
  const std::size_t n = orb.nbf(), m = aux.nbf();
  std::vector<double> D(n * n, 0.1), c(m, 0.1), pts{0.3, 0.2, 0.5, 0.1, 0.4, 0.9};
  auto bad_shell = [](auto&& mut) {
    Shell s = sh(1, 1.0);
    mut(s);
    return std::vector<Shell>{s};
  };
  // Basis constructor
  expect_throw<IA>("Basis: l = 11", [&] { Basis(bad_shell([](Shell& s) { s.l = 11; }), Angular::Spherical); });
  expect_throw<IA>("Basis: l = -1", [&] { Basis(bad_shell([](Shell& s) { s.l = -1; }), Angular::Spherical); });
  expect_throw<IA>("Basis: l = INT_MAX", [&] { Basis(bad_shell([](Shell& s) { s.l = INT_MAX; }), Angular::Spherical); });
  expect_throw<IA>("Basis: l = INT_MIN", [&] { Basis(bad_shell([](Shell& s) { s.l = INT_MIN; }), Angular::Cartesian); });
  expect_throw<IA>("Basis: no primitives", [&] { Basis(bad_shell([](Shell& s) { s.exponents.clear(); s.coefficients.clear(); }), Angular::Spherical); });
  expect_throw<IA>("Basis: exponent 0", [&] { Basis(bad_shell([](Shell& s) { s.exponents[0] = 0; }), Angular::Spherical); });
  expect_throw<IA>("Basis: exponent -1", [&] { Basis(bad_shell([](Shell& s) { s.exponents[0] = -1; }), Angular::Spherical); });
  expect_throw<IA>("Basis: exponent NaN", [&] { Basis(bad_shell([](Shell& s) { s.exponents[0] = kNaN; }), Angular::Spherical); });
  expect_throw<IA>("Basis: exponent inf", [&] { Basis(bad_shell([](Shell& s) { s.exponents[0] = kInf; }), Angular::Spherical); });
  expect_throw<IA>("Basis: exponent -inf", [&] { Basis(bad_shell([](Shell& s) { s.exponents[0] = -kInf; }), Angular::Spherical); });
  expect_throw<IA>("Basis: exponent above the limit", [&] { Basis(bad_shell([](Shell& s) { s.exponents[0] = 1e30; }), Angular::Spherical); });
  expect_throw<IA>("Basis: ncontr 0", [&] { Basis(bad_shell([](Shell& s) { s.ncontr = 0; }), Angular::Spherical); });
  expect_throw<IA>("Basis: ncontr -1", [&] { Basis(bad_shell([](Shell& s) { s.ncontr = -1; }), Angular::Spherical); });
  expect_throw<IA>("Basis: ncontr INT_MAX", [&] { Basis(bad_shell([](Shell& s) { s.ncontr = INT_MAX; }), Angular::Spherical); });
  expect_throw<IA>("Basis: coefficient count too small", [&] { Basis(bad_shell([](Shell& s) { s.coefficients.clear(); }), Angular::Spherical); });
  expect_throw<IA>("Basis: coefficient count too large", [&] { Basis(bad_shell([](Shell& s) { s.coefficients.push_back(1); }), Angular::Spherical); });
  expect_throw<IA>("Basis: all coefficients zero (unit)", [&] { Basis(bad_shell([](Shell& s) { s.coefficients[0] = 0; }), Angular::Spherical); });
  expect_throw<IA>("Basis: normalization out of range", [&] { Basis({sh(0, 1.0)}, Angular::Spherical, static_cast<Normalization>(7)); });
  expect_throw<IA>("Basis: angular out of range", [&] { Basis({sh(0, 1.0)}, static_cast<Angular>(9)); });
  expect_throw<IA>("Basis: NaN centre", [&] { Basis(bad_shell([](Shell& s) { s.center[0] = kNaN; }), Angular::Spherical); });
  expect_ok("Basis: empty", [&] { Basis({}, Angular::Spherical); });
  expect_ok("Basis: duplicate shells", [&] { Basis({sh(0, 1.0), sh(0, 1.0), sh(0, 1.0)}, Angular::Spherical); });
  expect_ok("Basis: copy and move", [&] { Basis a = orb; Basis b = std::move(a); (void)b.nbf(); });
  // Basis::shell(i) / offset(i) are unchecked accessors of the kernels (assert in debug builds): i < nshell() is a
  // precondition, documented in docs/robustness.md; the C accessors check the index.
  // options
  ExecOptions big_t;
  big_t.nthreads = max_nthreads + 1;
  expect_throw<IA>("nthreads above max (overlap)", [&] { overlap(orb, big_t); });
  expect_throw<IA>("nthreads above max (build_jk)", [&] { build_jk(orb, D, true, true, big_t); });
  for (double w : {kNaN, kInf, -kInf, 1e101}) {
    ExecOptions o = one;
    o.omega = w;
    expect_throw<IA>("omega bad (coulomb_2c)", [&] { coulomb_2c(aux, o); });
    expect_throw<IA>("omega bad (coulomb_3c)", [&] { coulomb_3c(orb, aux, o); });
    expect_throw<IA>("omega bad (coulomb_4c)", [&] { coulomb_4c(orb, o); });
    expect_throw<IA>("omega bad (build_jk)", [&] { build_jk(orb, D, true, true, o); });
    expect_throw<IA>("omega bad (contract_3c_density)", [&] { contract_3c_density(orb, aux, FitMetric::Coulomb, D, o); });
    expect_throw<IA>("omega bad (DensityFitter)", [&] { FitOptions f; f.exec = o; DensityFitter x(aux, f); });
    expect_throw<IA>("omega bad (coulomb_matrix_ri)", [&] { coulomb_matrix_ri(orb, aux, D, o); });
  }
  {
    ExecOptions o = one;
    o.screening.threshold = kNaN;
    expect_throw<IA>("threshold NaN (coulomb_4c)", [&] { coulomb_4c(orb, o); });
    expect_throw<IA>("threshold NaN (build_jk)", [&] { build_jk(orb, D, true, true, o); });
  }
  for (std::size_t bb : {std::size_t{0}, std::size_t{1}, std::size_t{7}}) {
    ExecOptions o = one;
    o.buffer_bytes = bb;
    expect_ok("buffer_bytes tiny (build_jk)", [&] { (void)build_jk(orb, D, true, true, o); });
  }
  // angular type and size mismatches
  expect_throw<IA>("mixed Angular (overlap bra/ket)", [&] { overlap(orb, orb_cart, one); });
  expect_throw<IA>("mixed Angular (coulomb_3c)", [&] { coulomb_3c(orb_cart, aux, one); });
  expect_throw<IA>("mixed Angular (overlap_3c)", [&] { overlap_3c(orb, cb({sh(0, 1.0)}, Angular::Cartesian), one); });
  expect_throw<IA>("mixed Angular (DensityFitter::fit)", [&] {
    DensityFitter f(aux);
    std::vector<double> Dc(orb_cart.nbf() * orb_cart.nbf(), 0.1);
    (void)f.fit(orb_cart, Dc);
  });
  expect_throw<IA>("multipole order 5", [&] { multipole(orb, {0, 0, 0}, 5, one); });
  expect_throw<IA>("multipole order -1", [&] { multipole(orb, {0, 0, 0}, -1, one); });
  expect_throw<IA>("multipole order INT_MAX", [&] { multipole(orb, {0, 0, 0}, INT_MAX, one); });
  expect_throw<IA>("nuclear: NULL out for a non-empty tensor", [&] {
    const PointCharge q{1.0, {0, 0, 2}};
    nuclear(orb, std::span<const PointCharge>(&q, 1), static_cast<double*>(nullptr), one);
  });
  expect_throw<IA>("overlap: NULL out for a non-empty tensor", [&] { overlap(orb, static_cast<double*>(nullptr), one); });
  expect_ok("overlap: NULL out for an empty basis", [&] { overlap(cb({}), static_cast<double*>(nullptr), one); });
  expect_ok("nuclear: NaN charge", [&] {
    const PointCharge q{kNaN, {0, 0, 2}};
    (void)nuclear(orb, std::span<const PointCharge>(&q, 1), one);
  });
  expect_ok("nuclear: NaN position", [&] {
    const PointCharge q{1.0, {kNaN, 0, 2}};
    (void)nuclear(orb, std::span<const PointCharge>(&q, 1), one);
  });
  expect_ok("nuclear: no charges", [&] { (void)nuclear(orb, {}, one); });
  // span entry points: wrong sizes
  std::vector<double> short_D(n * n - 1, 0.1), long_D(n * n + 1, 0.1), ragged_pts{0.1, 0.2, 0.3, 0.4};
  expect_throw<IA>("build_jk: D one short", [&] { (void)build_jk(orb, short_D, true, true, one); });
  expect_throw<IA>("build_jk: D one long", [&] { (void)build_jk(orb, long_D, true, true, one); });
  expect_ok("build_jk: zero densities", [&] { (void)build_jk(orb, {}, true, true, one); });
  expect_throw<IA>("build_jk: D non-square (n x (n+1))", [&] {
    std::vector<double> x(n * (n + 1), 0.1);
    (void)build_jk(orb, x, true, true, one);
  });
  expect_ok("build_jk: two densities", [&] {
    std::vector<double> x(2 * n * n, 0.1);
    (void)build_jk(orb, x, true, true, one);
  });
  expect_throw<IA>("point_potential: points not a multiple of 3", [&] { (void)point_potential(orb, ragged_pts, one); });
  expect_throw<IA>("point_potential_hessian: points not a multiple of 3", [&] { (void)point_potential_hessian(orb, ragged_pts, one); });
  expect_throw<IA>("contract_point_potential: wrong F", [&] { (void)contract_point_potential(orb, pts, std::span<const double>(D).first(5), one); });
  expect_throw<IA>("contract_3c_density: wrong D", [&] { (void)contract_3c_density(orb, aux, FitMetric::Coulomb, short_D, one); });
  expect_throw<IA>("contract_3c_coefficients: wrong c", [&] { (void)contract_3c_coefficients(orb, aux, FitMetric::Coulomb, std::span<const double>(c).first(m - 1), one); });
  expect_throw<IA>("coulomb_matrix_ri: wrong D", [&] { (void)coulomb_matrix_ri(orb, aux, short_D, one); });
  expect_throw<IA>("fit_density: wrong D", [&] { (void)fit_density(orb, aux, short_D, FitOptions{}); });
  expect_throw<IA>("DensityFitter::fit: wrong D", [&] { DensityFitter f(aux); (void)f.fit(orb, short_D); });
  expect_ok("DensityFitter::fit: zero densities", [&] { DensityFitter f(aux); (void)f.fit(orb, {}); });
  expect_throw<IA>("coulomb_3c_pairs: pair out of range", [&] {
    const ShellPair p{99, 0};
    (void)coulomb_3c_pairs(orb, aux, std::span<const ShellPair>(&p, 1), one);
  });
  expect_throw<IA>("coulomb_3c_pairs: pair j > i", [&] {
    const ShellPair p{0, 3};
    (void)coulomb_3c_pairs(orb, aux, std::span<const ShellPair>(&p, 1), one);
  });
  expect_throw<IA>("pair_blocks_size: pair out of range", [&] {
    const ShellPair p{99, 0};
    (void)pair_blocks_size(orb, aux, std::span<const ShellPair>(&p, 1));
  });
  // mo_eri: nmo = 0, huge, wrong sizes
  {
    std::vector<double> cm(n * 2, 0.1), out(16, 0.0);
    const MOCoefficients ok{2, cm};
    expect_ok("mo_eri: valid", [&] { std::vector<double> o2(16); mo_eri(orb, ok, ok, ok, ok, o2, one); });
    expect_throw<IA>("mo_eri: output one short", [&] { std::vector<double> o2(15); mo_eri(orb, ok, ok, ok, ok, o2, one); });
    expect_throw<IA>("mo_eri: output one long", [&] { std::vector<double> o2(17); mo_eri(orb, ok, ok, ok, ok, o2, one); });
    expect_throw<IA>("mo_eri: C too short", [&] { mo_eri(orb, MOCoefficients{3, cm}, ok, ok, ok, out, one); });
    expect_throw<std::length_error>("mo_eri: nmo huge", [&] { mo_eri(orb, MOCoefficients{std::size_t{1} << 62, cm}, ok, ok, ok, out, one); });
    expect_throw<std::length_error>("mo_eri: nmo SIZE_MAX", [&] { mo_eri(orb, MOCoefficients{~std::size_t{0}, cm}, ok, ok, ok, out, one); });
    expect_no_crash("mo_eri: nmo 0 (empty output)", [&] {
      std::vector<double> none;
      mo_eri(orb, MOCoefficients{0, {}}, ok, ok, ok, none, one);
    });
    expect_no_crash("mo_eri_half: nmo huge", [&] {
      mo_eri_half(orb, MOCoefficients{std::size_t{1} << 62, cm}, ok, ok, [](std::size_t, std::size_t, std::span<const double>) {}, one);
    });
    expect_throw<std::runtime_error>("mo_eri_half: throwing sink", [&] {
      mo_eri_half(orb, ok, ok, ok, [](std::size_t, std::size_t, std::span<const double>) { throw std::runtime_error("sink"); }, one);
    });
  }
  // sizes beyond the representable range
  expect_throw<std::length_error>("coulomb_4c: nbf > 65535", [&] {
    std::vector<Shell> v;
    for (int i = 0; i < 66000; ++i) v.push_back(sh(0, 1.0, {0.001 * (i % 100), 0, 0}));
    (void)coulomb_4c(cb(std::move(v)), one);
  });
  // empty bases and zero atoms
  {
    const Basis e = cb({});
    expect_ok("empty: overlap", [&] { CHECK(overlap(e, one).empty()); });
    expect_ok("empty: coulomb_2c / 3c / 4c", [&] {
      (void)coulomb_2c(e, one);
      (void)coulomb_3c(e, e, one);
      (void)coulomb_4c(e, one);
      (void)coulomb_3c(orb, e, one);
      (void)coulomb_3c(e, aux, one);
    });
    expect_ok("empty: build_jk", [&] { (void)build_jk(e, {}, true, true, one); });
    expect_ok("empty: point_potential", [&] { (void)point_potential(e, pts, one); });
    expect_no_crash("empty: DensityFitter", [&] { DensityFitter f(e); (void)f.fit(e, {}); });
    expect_no_crash("empty aux with a non-empty orbital basis: DensityFitter", [&] { DensityFitter f(e); (void)f.fit(orb, D); });
    expect_no_crash("empty: PointPotentialPlan", [&] { PointPotentialPlan p(e); (void)point_potential(p, pts, one); });
    expect_no_crash("empty: workspace_bytes", [&] { (void)workspace_bytes(Workload::BuildJK, e, one); });
    expect_no_crash("empty: coulomb_3c_significant_pairs", [&] { (void)coulomb_3c_significant_pairs(e, e, one); });
    expect_no_crash("empty: StoredJK", [&] { (void)StoredJK::create(e, one, 1 << 20); });
  }
  // aux basis with duplicate shells: singular metric
  {
    const Basis dup = cb({sh(0, 1.0), sh(0, 1.0), sh(1, 0.5), sh(1, 0.5)});
    std::vector<double> Dd(n * n, 0.1);
    expect_no_crash("duplicate aux shells: DensityFitter auto", [&] { DensityFitter f(dup); (void)f.fit(orb, Dd); });
    expect_throw<std::runtime_error>("duplicate aux shells: Cholesky only", [&] {
      FitOptions fo;
      fo.solver = FitOptions::Solver::Cholesky;
      fo.exec = one;
      DensityFitter f(dup, fo);
    });
    expect_no_crash("duplicate aux shells: Eigen", [&] {
      FitOptions fo;
      fo.solver = FitOptions::Solver::Eigen;
      DensityFitter f(dup, fo);
      (void)f.fit(orb, Dd);
    });
    expect_no_crash("duplicate aux shells: overlap metric", [&] {
      FitOptions fo;
      fo.metric = FitMetric::Overlap;
      DensityFitter f(dup, fo);
      (void)f.fit(orb, Dd);
    });
    expect_no_crash("duplicate aux shells: conserve_charge", [&] {
      FitOptions fo;
      fo.conserve_charge = true;
      DensityFitter f(dup, fo);
      (void)f.fit(orb, Dd);
    });
    expect_no_crash("duplicate aux shells: b_tensor_packed", [&] { DensityFitter f(dup); (void)f.b_tensor_packed(orb); });
    expect_no_crash("duplicate aux shells: coulomb_matrix_ri", [&] { (void)coulomb_matrix_ri(orb, dup, Dd, one); });
    BArgs a;  // the same through the C handle
    a.l = {0, 0, 1, 1};
    a.centers.assign(12, 0.0);
    a.nprim = {1, 1, 1, 1};
    a.ncontr = {1, 1, 1, 1};
    a.exps = {1.0, 1.0, 0.5, 0.5};
    a.coefs = {1, 1, 1, 1};
    a.nshell = 4;
    a.nexps = a.ncoefs = 4;
    bite_basis* h = nullptr;
    REQUIRE(a.call(&h) == 0);
    std::vector<double> cc(100, 0), Dc(169, 0.1);
    bite_fit_options fo;
    bite_fit_options_init(&fo);
    fo.exec.nthreads = 1;
    for (int solver : {BITE_FIT_SOLVER_AUTO, BITE_FIT_SOLVER_CHOLESKY, BITE_FIT_SOLVER_EIGEN}) {
      fo.solver = solver;
      const int st = bite_fit_density(H().orb, h, 1, Dc.data(), 169, cc.data(), 8, nullptr, 0, &fo);
      if (st < 0 || st > 5) fail_row("duplicate aux shells (C): invalid status");
      if (solver == BITE_FIT_SOLVER_CHOLESKY && st != BITE_ERR_INTERNAL)
        fail_row("duplicate aux shells (C, Cholesky only): status " + std::to_string(st) + ", expected INTERNAL");
      if (solver == BITE_FIT_SOLVER_AUTO && st != 0) fail_row("duplicate aux shells (C, auto): " + std::string(bite_last_error()));
    }
    bite_basis_destroy(h);
  }
  // PointPotentialPlan moved-from state
  expect_throw<IA>("PointPotentialPlan: moved-from plan, evaluate", [&] {
    PointPotentialPlan p(orb);
    PointPotentialPlan q = std::move(p);
    (void)point_potential(p, pts, one);
  });
  expect_throw<IA>("PointPotentialPlan: moved-from plan, basis()", [&] {
    PointPotentialPlan p(orb);
    PointPotentialPlan q = std::move(p);
    (void)p.basis();
  });
  expect_ok("PointPotentialPlan: budget 0", [&] { PointPotentialPlan p(orb, false, one, 0); (void)point_potential(p, pts, one); });
  expect_throw<IA>("PointPotentialPlan: no gradient, gradient call", [&] {
    PointPotentialPlan p(orb, false, one);
    std::vector<double> L(3 * n * n, 0.1), R(3 * n * n, 0.1), g1(3 * n, 0.0), g2(9, 0.0);
    contract_point_potential_gradient(p, pts, L, R, g1, g2, one);
  });
  expect_throw<IA>("PointPotentialPlan: ragged points", [&] {
    PointPotentialPlan p(orb);
    (void)point_potential(p, ragged_pts, one);
  });
  // StoredJK
  {
    expect_ok("StoredJK: budget 0 gives nullopt", [&] { CHECK(!StoredJK::create(orb, one, 0).has_value()); });
    expect_ok("StoredJK: budget 1 gives nullopt", [&] { CHECK(!StoredJK::create(orb, one, 1).has_value()); });
    expect_no_crash("StoredJK: load from a missing file", [&] {
      std::string why;
      CHECK(!StoredJK::load("/nonexistent/dir/x.jk", orb, one, 1 << 20, &why).has_value());
    });
    expect_no_crash("StoredJK: open_streaming on a missing file", [&] {
      std::string why;
      CHECK(!StoredJK::open_streaming("/nonexistent/dir/x.jk", orb, one, 1 << 20, &why).has_value());
    });
    expect_throw<std::runtime_error>("StoredJK: create_streaming into a missing directory", [&] {
      std::string why;
      (void)StoredJK::create_streaming("/nonexistent/dir/x.jk", orb, one, 1 << 20, &why);
    });
    expect_no_crash("StoredJK: load with an empty path", [&] {
      std::string why;
      CHECK(!StoredJK::load("", orb, one, 1 << 20, &why).has_value());
    });
    auto st = StoredJK::create(orb, one, std::size_t{1} << 30);
    REQUIRE(st.has_value());
    expect_no_crash("StoredJK::contract: J and K NULL", [&] { st->contract(1, D.data(), nullptr, nullptr, one); });
    expect_throw<IA>("StoredJK::contract: nthreads above max", [&] {
      std::vector<double> J(n * n);
      st->contract(1, D.data(), J.data(), nullptr, big_t);
    });
    expect_throw<IA>("StoredJK::bytes_needed: omega NaN", [&] {
      ExecOptions o = one;
      o.omega = kNaN;
      (void)StoredJK::bytes_needed(orb, o);
    });
    for (std::size_t bb : {std::size_t{0}, std::size_t{1}, std::size_t{64}}) {
      expect_no_crash("StoredJK::create_streaming: tiny buffer", [&] {
        const auto path = std::filesystem::temp_directory_path() / ("bite_rob_stream_" + std::to_string(bb) + ".jk");
        std::string why;
        auto s = StoredJK::create_streaming(path, orb, one, bb, &why);
        if (s.has_value()) fail_row("StoredJK::create_streaming accepted a buffer of " + std::to_string(bb) + " bytes");
        std::error_code ec;
        std::filesystem::remove(path, ec);
      });
    }
  }
  report_failures("C++ API");
}

// ---------------------------------------------------------------------------------------------------------------
// 4. nested OpenMP regions and concurrent callers
TEST_CASE("robustness: calls from inside OpenMP regions and from several std::threads") {
  const Watched watched("calls from inside OpenMP regions and from several std::threads");
  H();
  const Basis orb = orb_basis(), aux = aux_basis();
  const std::size_t n = orb.nbf();
  ExecOptions o1;
  o1.nthreads = 1;
  const std::vector<double> S0 = overlap(orb, o1), T3 = coulomb_3c(orb, aux, o1), Q0 = coulomb_4c(orb, o1);
  std::vector<double> D(n * n);
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < n; ++j) D[i * n + j] = 1.0 / static_cast<double>(1 + i + j);
  const JKResult jk0 = build_jk(orb, D, true, true, o1);
  const std::vector<double> J0 = coulomb_matrix_ri(orb, aux, D, o1);
  std::atomic<int> nbad{0};
  std::mutex mu;
  auto check = [&](const char* what, bool ok) {
    if (!ok) {
      ++nbad;
      std::lock_guard<std::mutex> g(mu);
      fail_row(std::string("nested: ") + what);
    }
  };
  auto same = [](const std::vector<double>& a, const std::vector<double>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * 8) == 0;
  };
  auto body = [&](int inner_threads) {
    ExecOptions o;
    o.nthreads = inner_threads;
    check("overlap", same(overlap(orb, o), S0));
    check("coulomb_3c", same(coulomb_3c(orb, aux, o), T3));
    check("coulomb_4c", same(coulomb_4c(orb, o), Q0));
    const JKResult jk = build_jk(orb, D, true, true, o);
    check("build_jk J", same(jk.J, jk0.J));
    check("build_jk K", same(jk.K, jk0.K));
    check("coulomb_matrix_ri", same(coulomb_matrix_ri(orb, aux, D, o), J0));
    ExecOptions bad_o;
    bad_o.nthreads = max_nthreads + 1;
    bool threw = false;
    try {
      (void)overlap(orb, bad_o);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    check("exception inside a region", threw);
  };
#ifdef _OPENMP
  const int save_levels = omp_get_max_active_levels();
  for (int levels : {1, 2, 4}) {
    omp_set_max_active_levels(levels);
    for (int inner : {0, 1, 2, 3}) {
      wd().ticks++;
      wd().what = "nested OpenMP";
#pragma omp parallel num_threads(3)
      { body(inner); }
#pragma omp parallel for num_threads(4) schedule(dynamic, 1)
      for (int it = 0; it < 8; ++it) body(inner);
    }
  }
  omp_set_max_active_levels(save_levels);
#else
  body(1);
#endif
  {  // concurrent std::threads: results identical, the error channel is per thread
    std::atomic<int> errs{0};
    std::vector<std::thread> th;
    for (int t = 0; t < 6; ++t)
      th.emplace_back([&, t] {
        for (int rep = 0; rep < 4; ++rep) {
          if (t % 2 == 0) {
            bite_basis* b = nullptr;
            BArgs a;
            a.exps[0] = -1.0 - t;
            if (a.call(&b) != BITE_ERR_INVALID_ARGUMENT) ++errs;
            const std::string msg = bite_last_error();
            if (msg.empty()) ++errs;
            std::this_thread::yield();
            if (msg != bite_last_error()) ++errs;
          } else {
            ExecOptions o;
            o.nthreads = 2;
            if (!same(overlap(orb, o), S0)) ++errs;
          }
        }
      });
    for (auto& x : th) x.join();
    check("std::threads", errs == 0);
  }
  report_failures("nested OpenMP / threads");
}

// ---------------------------------------------------------------------------------------------------------------
// 5. corrupted files: random mutations of valid StoredJK / basis / ECP files
std::string slurp(const std::filesystem::path& p) {
  std::ifstream f(p, std::ios::binary);
  return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}
void spit(const std::filesystem::path& p, const std::string& s) {
  std::ofstream f(p, std::ios::binary | std::ios::trunc);
  f.write(s.data(), static_cast<std::streamsize>(s.size()));
}

TEST_CASE("robustness: corrupted StoredJK files") {
  const Watched watched("corrupted StoredJK files");
  const Basis orb = orb_basis();
  const std::size_t n = orb.nbf();
  ExecOptions o;
  o.nthreads = 1;
  const auto dir = std::filesystem::temp_directory_path() / "bite_robust_files";
  std::filesystem::create_directories(dir);
  const auto good = dir / "good.jk", bad = dir / "bad.jk";
  auto st = StoredJK::create(orb, o, std::size_t{1} << 30);
  REQUIRE(st.has_value());
  st->save(good);
  const std::string base = slurp(good);
  REQUIRE(base.size() > 64);
  std::vector<double> D(n * n, 0.1), J(n * n), K(n * n);
  std::mt19937_64 rng(20261224);
  auto try_file = [&](const std::string& what, const std::string& bytes) {
    spit(bad, bytes);
    wd().ticks++;
    wd().what = "corrupted StoredJK";
    for (int mode = 0; mode < 2; ++mode) {
      try {
        std::string why;
        auto s = mode == 0 ? StoredJK::load(bad, orb, o, std::size_t{1} << 30, &why)
                           : StoredJK::open_streaming(bad, orb, o, std::size_t{1} << 20, &why);
        if (s.has_value()) s->contract(1, D.data(), J.data(), K.data(), o);
      } catch (const std::invalid_argument&) {
      } catch (const std::runtime_error&) {
      } catch (const std::length_error&) {
      } catch (const std::bad_alloc&) {
      } catch (const std::exception& e) {
        fail_row("StoredJK file [" + what + "]: undocumented exception " + std::string(typeid(e).name()) + ": " + e.what());
      }
    }
  };
  try_file("unchanged", base);
  try_file("empty", "");
  for (std::size_t len : {1u, 2u, 7u, 8u, 15u, 16u, 31u, 32u, 40u, 48u, 63u, 64u, 65u, 100u})
    try_file("truncated to " + std::to_string(len), base.substr(0, std::min<std::size_t>(len, base.size())));
  try_file("truncated by one", base.substr(0, base.size() - 1));
  try_file("truncated by 8", base.substr(0, base.size() - 8));
  try_file("one extra byte", base + "x");
  try_file("zeros", std::string(base.size(), '\0'));
  try_file("0xFF", std::string(base.size(), '\xff'));
  for (std::size_t pos = 0; pos < std::min<std::size_t>(base.size(), 160); ++pos)
    for (unsigned v : {0x00u, 0xffu, 0x7fu, 0x80u}) {
      std::string s = base;
      s[pos] = static_cast<char>(v);
      try_file("byte " + std::to_string(pos) + " = " + std::to_string(v), s);
    }
  for (int it = 0; it < 400; ++it) {
    std::string s = base;
    const int nflip = 1 + static_cast<int>(rng() % 4);
    for (int k = 0; k < nflip; ++k) s[rng() % s.size()] ^= static_cast<char>(1u << (rng() % 8));
    if (rng() % 5 == 0) s.resize(rng() % s.size());
    try_file("random mutation " + std::to_string(it), s);
  }
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
  report_failures("StoredJK files");
}

TEST_CASE("robustness: malformed basis and ECP files") {
  const Watched watched("malformed basis and ECP files");
  H();
  const auto dir = std::filesystem::temp_directory_path() / "bite_robust_text";
  std::filesystem::create_directories(dir);
  const auto src = std::filesystem::path(BITE_SOURCE_DIR) / "data" / "basis" / "sto-3g.gbs";
  const std::string base = slurp(src);
  REQUIRE(!base.empty());
  const auto ecp_src = std::filesystem::path(BITE_SOURCE_DIR) / "tests" / "unit" / "data" / "ecp_test.gbs";
  const std::string ecp_base = slurp(ecp_src);
  REQUIRE(!ecp_base.empty());
  std::mt19937_64 rng(1224);
  const std::vector<Atom> atoms{{1, {0, 0, 0}}, {8, {0, 0, 1.8}}};
  auto mutate = [&](const std::string& b) {
    std::string s = b;
    switch (rng() % 7) {
      case 0: s[rng() % s.size()] = static_cast<char>(rng() & 0xff); break;
      case 1: s.resize(rng() % s.size()); break;
      case 2: {
        const std::size_t p = s.find('\n', rng() % s.size());
        if (p != std::string::npos) {
          const std::size_t q = s.find('\n', p + 1);
          s.erase(p, q == std::string::npos ? std::string::npos : q - p);
        }
        break;
      }
      case 3: {
        static const char* v[] = {"nan", "inf", "-1", "0", "99999999999999999999", "1e999", "-0.0", "1d5", "0x10", "2147483648", "-2147483649"};
        std::size_t p = rng() % s.size();
        while (p < s.size() && !std::isdigit(static_cast<unsigned char>(s[p]))) ++p;
        std::size_t q = p;
        while (q < s.size() && !std::isspace(static_cast<unsigned char>(s[q]))) ++q;
        if (p < s.size()) s.replace(p, q - p, v[rng() % (sizeof v / sizeof *v)]);
        break;
      }
      case 4: s.insert(rng() % s.size(), std::string(1 + rng() % 8, static_cast<char>(rng() & 0xff))); break;
      case 5: {
        const std::size_t p = s.find('\n', rng() % s.size());
        if (p != std::string::npos) s.insert(p, s.substr(p, std::min<std::size_t>(s.size() - p, 40)));
        break;
      }
      default: s.insert(rng() % s.size(), "\n****\n"); break;
    }
    return s;
  };
  auto guarded = [&](const char* what, auto&& f) {
    wd().ticks++;
    wd().what = what;
    try {
      f();
    } catch (const std::runtime_error&) {
    } catch (const std::invalid_argument&) {
    } catch (const std::out_of_range&) {
    } catch (const std::length_error&) {
    } catch (const std::bad_alloc&) {
    } catch (const std::exception& e) {
      fail_row(std::string(what) + ": undocumented exception " + typeid(e).name() + ": " + e.what());
    }
  };
  for (int it = 0; it < 1500; ++it) {
    const std::string s = mutate(base);
    guarded("parse_gaussian94 (mutated)", [&] {
      const BasisSet set = parse_gaussian94(s);
      if (set.has_element(1) && set.has_element(8)) {
        const Basis b = make_basis(atoms, set, Angular::Spherical);
        ExecOptions o;
        o.nthreads = 1;
        if (b.nbf() < 60) (void)overlap(b, o);
      }
    });
    const std::string e = mutate(ecp_base);
    guarded("parse_gaussian94_ecp (mutated)", [&] {
      const EcpSet es = parse_gaussian94_ecp(e);
      const std::vector<Atom> a2{{37, {0, 0, 0}}, {53, {0, 0, 2.5}}, {1, {0, 1, 0}}};
      (void)make_ecp(a2, es);
    });
    guarded("parse_gaussian94 (mutated ecp file)", [&] { (void)parse_gaussian94(mutate(ecp_base)); });
  }
  const auto p = dir / "m.gbs";
  for (int it = 0; it < 150; ++it) {
    spit(p, mutate(base));
    wd().ticks++;
    bite_basis* b = nullptr;
    const int Z[2] = {1, 8};
    const double xyz[6] = {0, 0, 0, 0, 0, 1.8};
    const int st = bite_basis_from_gaussian94(&b, p.string().c_str(), 2, Z, xyz, 1, 0);
    if (st < 0 || st > 5) fail_row("bite_basis_from_gaussian94: invalid status");
    if (st != 0 && b) fail_row("bite_basis_from_gaussian94: *out set on failure");
    bite_basis_destroy(b);
    bite_ecp_set* es = nullptr;
    spit(p, mutate(ecp_base));
    const int st2 = bite_load_gaussian94_ecp(&es, p.string().c_str());
    if (st2 < 0 || st2 > 5) fail_row("bite_load_gaussian94_ecp: invalid status");
    if (st2 == 0) {
      bite_ecp_centers* ec = nullptr;
      const int Zi[3] = {37, 53, 1};
      const double x3[9] = {0, 0, 0, 0, 0, 2.5, 0, 1, 0};
      const int s3 = bite_make_ecp(&ec, es, 3, Zi, x3);
      if (s3 < 0 || s3 > 5) fail_row("bite_make_ecp: invalid status");
      bite_ecp_centers_destroy(ec);
    }
    bite_ecp_set_destroy(es);
  }
  {  // argument errors of the file entry points
    bite_basis* b = nullptr;
    const int Z[2] = {1, 8};
    const double xyz[6] = {0, 0, 0, 0, 0, 1.8};
    const std::string good = src.string();
    auto chk = [&](const char* nm, int st, int want) {
      if (st != want)
        fail_row(std::string("bite_basis_from_gaussian94 [") + nm + "]: status " + std::to_string(st) + ", expected " + std::to_string(want));
      if (b) fail_row(std::string("bite_basis_from_gaussian94 [") + nm + "]: *out set");
    };
    chk("path NULL", bite_basis_from_gaussian94(&b, nullptr, 2, Z, xyz, 1, 0), BITE_ERR_INVALID_ARGUMENT);
    chk("path missing", bite_basis_from_gaussian94(&b, "/nonexistent/x.gbs", 2, Z, xyz, 1, 0), BITE_ERR_IO);
    chk("path empty", bite_basis_from_gaussian94(&b, "", 2, Z, xyz, 1, 0), BITE_ERR_IO);
    chk("path a directory", bite_basis_from_gaussian94(&b, dir.string().c_str(), 2, Z, xyz, 1, 0), BITE_ERR_IO);
    chk("natom -1", bite_basis_from_gaussian94(&b, good.c_str(), -1, Z, xyz, 1, 0), BITE_ERR_INVALID_ARGUMENT);
    chk("Z NULL", bite_basis_from_gaussian94(&b, good.c_str(), 2, nullptr, xyz, 1, 0), BITE_ERR_INVALID_ARGUMENT);
    chk("xyz NULL", bite_basis_from_gaussian94(&b, good.c_str(), 2, Z, nullptr, 1, 0), BITE_ERR_INVALID_ARGUMENT);
    chk("normalization 9", bite_basis_from_gaussian94(&b, good.c_str(), 2, Z, xyz, 1, 9), BITE_ERR_INVALID_ARGUMENT);
    for (int z : {0, -1, 119, 1000, INT_MAX, INT_MIN}) {
      const int Zb[2] = {1, z};
      const int st = bite_basis_from_gaussian94(&b, good.c_str(), 2, Zb, xyz, 1, 0);
      if (st == 0) fail_row("bite_basis_from_gaussian94: atomic number " + std::to_string(z) + " accepted");
      if (st < 0 || st > 5) fail_row("invalid status for bad Z");
      if (b) fail_row("bite_basis_from_gaussian94: bad Z, *out set");
    }
    {
      bite_basis* e = nullptr;
      const int st = bite_basis_from_gaussian94(&e, good.c_str(), 0, nullptr, nullptr, 1, 0);
      if (st != 0) fail_row(std::string("bite_basis_from_gaussian94: zero atoms: ") + bite_last_error());
      bite_basis_destroy(e);
    }
    {
      const double bad_xyz[6] = {0, 0, kNaN, 0, kInf, 1.8};
      bite_basis* e = nullptr;
      const int st = bite_basis_from_gaussian94(&e, good.c_str(), 2, Z, bad_xyz, 1, 0);
      if (st < 0 || st > 5) fail_row("bite_basis_from_gaussian94: NaN position, invalid status");
      bite_basis_destroy(e);
    }
    bite_ecp_set* es = nullptr;
    if (bite_load_gaussian94_ecp(nullptr, good.c_str()) == 0) fail_row("load_ecp: out NULL accepted");
    if (bite_load_gaussian94_ecp(&es, nullptr) == 0) fail_row("load_ecp: path NULL accepted");
    if (bite_load_gaussian94_ecp(&es, "/nonexistent/x.gbs") != BITE_ERR_IO) fail_row("load_ecp: missing path is not IO");
    REQUIRE(bite_load_gaussian94_ecp(&es, ecp_src.string().c_str()) == 0);
    bite_ecp_centers* ec = nullptr;
    const int Zi[2] = {37, 1};
    const double x2[6] = {0, 0, 0, 0, 0, 2.0};
    if (bite_make_ecp(&ec, nullptr, 2, Zi, x2) == 0) fail_row("make_ecp: set NULL accepted");
    if (bite_make_ecp(&ec, es, -1, Zi, x2) == 0) fail_row("make_ecp: natom -1 accepted");
    if (bite_make_ecp(&ec, es, 2, nullptr, x2) == 0) fail_row("make_ecp: Z NULL accepted");
    if (bite_make_ecp(&ec, es, 2, Zi, nullptr) == 0) fail_row("make_ecp: xyz NULL accepted");
    for (int z : {0, -1, 119, INT_MAX, INT_MIN}) {
      const int Zb[2] = {z, 1};
      const int st = bite_make_ecp(&ec, es, 2, Zb, x2);
      if (st < 0 || st > 5) fail_row("make_ecp: invalid status for bad Z");
      bite_ecp_centers_destroy(ec);
      ec = nullptr;
    }
    REQUIRE(bite_make_ecp(&ec, es, 2, Zi, x2) == 0);
    std::vector<double> out(4096);
    bite_exec_options o;
    bite_exec_options_init(&o);
    o.nthreads = 1;
    for (const bite_basis* bb : {static_cast<const bite_basis*>(nullptr), static_cast<const bite_basis*>(H().orb), static_cast<const bite_basis*>(H().empty)}) {
      const int st = bite_ecp(bb, ec, out.data(), 4096, &o);
      if (st < 0 || st > 5) fail_row("bite_ecp: invalid status");
      if (!bb && st == 0) fail_row("bite_ecp: NULL basis accepted");
    }
    if (bite_ecp(H().orb, nullptr, out.data(), 4096, &o) == 0) fail_row("bite_ecp: NULL centres accepted");
    if (bite_ecp(H().orb, ec, out.data(), 0, &o) == 0) fail_row("bite_ecp: nout 0 accepted");
    if (bite_ecp(H().orb, ec, nullptr, 4096, &o) == 0) fail_row("bite_ecp: NULL out accepted");
    bite_ecp_centers_destroy(ec);
    bite_ecp_set_destroy(es);
  }
  std::error_code ec2;
  std::filesystem::remove_all(dir, ec2);
  report_failures("text files");
}

// ---------------------------------------------------------------------------------------------------------------
// 6. functions outside the table: workspace estimates, creation of fitters / plans / stored objects, bounds, callbacks
TEST_CASE("robustness: remaining C functions") {
  const Watched watched("remaining C functions");
  const bite_basis *orb = H().orb, *aux = H().aux;
  bite_exec_options o;
  bite_exec_options_init(&o);
  o.nthreads = 1;
  int64_t bytes = 0;
  for (int w : {-1, 10, 11, INT_MAX, INT_MIN})
    if (bite_workspace_bytes(w, orb, aux, &o, 1, 0, 0, nullptr, &bytes) != BITE_ERR_INVALID_ARGUMENT)
      fail_row("workspace_bytes: workload " + std::to_string(w) + " accepted");
  if (bite_workspace_bytes(BITE_WORKLOAD_BUILD_JK, nullptr, aux, &o, 1, 0, 0, nullptr, &bytes) == 0) fail_row("workspace_bytes: orb NULL accepted");
  if (bite_workspace_bytes(BITE_WORKLOAD_BUILD_JK, orb, aux, &o, 1, 0, 0, nullptr, nullptr) == 0) fail_row("workspace_bytes: out NULL accepted");
  if (bite_workspace_bytes(BITE_WORKLOAD_THREE_CENTER, orb, nullptr, &o, 1, 0, 0, nullptr, &bytes) == 0) fail_row("workspace_bytes: aux NULL for 3c accepted");
  if (bite_workspace_bytes(BITE_WORKLOAD_MO_ERI, orb, aux, &o, 1, 0, 0, nullptr, &bytes) == 0) fail_row("workspace_bytes: nmo NULL for MO_ERI accepted");
  for (int64_t nd : {int64_t{-5}, kMin, kMax, int64_t{1} << 62, int64_t{0}}) {
    const int st = bite_workspace_bytes(BITE_WORKLOAD_BUILD_JK, orb, aux, &o, nd, 0, 0, nullptr, &bytes);
    if (st < 0 || st > 5) fail_row("workspace_bytes: ndens bad, invalid status");
  }
  for (int64_t v : {int64_t{-1}, kMin, kMax, int64_t{1} << 62}) {
    const int64_t nmo[4] = {v, 2, 2, 2};
    const int st = bite_workspace_bytes(BITE_WORKLOAD_MO_ERI, orb, aux, &o, 1, 0, 0, nmo, &bytes);
    if (st < 0 || st > 5) fail_row("workspace_bytes: nmo bad, invalid status");
  }
  for (int d : {-1, 5, INT_MAX, INT_MIN})  // 4 is valid since Q22 (AOValues deriv-4 estimate)
    if (bite_workspace_bytes(BITE_WORKLOAD_AO_VALUES, orb, aux, &o, 1, d, 0, nullptr, &bytes) == 0)
      fail_row("workspace_bytes: AO deriv " + std::to_string(d) + " accepted");
  if (bite_set_workspace_bytes_max(-1) != BITE_ERR_INVALID_ARGUMENT) fail_row("set_workspace_bytes_max(-1) accepted");
  if (bite_set_workspace_bytes_max(kMin) != BITE_ERR_INVALID_ARGUMENT) fail_row("set_workspace_bytes_max(INT64_MIN) accepted");
  if (bite_get_workspace_bytes_max(nullptr) == 0) fail_row("get_workspace_bytes_max(NULL) accepted");
  {
    std::vector<double> out(CAP), Dm(169, 0.1);
    for (int64_t cap : {int64_t{1}, int64_t{1024}}) {
      REQUIRE(bite_set_workspace_bytes_max(cap) == 0);
      const int st = bite_coulomb_4c(orb, out.data(), static_cast<int64_t>(out.size()), &o);
      if (st != 0 && st != BITE_ERR_OUT_OF_MEMORY) fail_row("workspace cap " + std::to_string(cap) + ": status " + std::to_string(st));
      const int st2 = bite_build_jk(orb, 1, Dm.data(), 169, out.data(), 169, out.data() + 200, 169, &o);
      if (st2 != 0 && st2 != BITE_ERR_OUT_OF_MEMORY) fail_row("workspace cap " + std::to_string(cap) + " (build_jk): status " + std::to_string(st2));
    }
    REQUIRE(bite_set_workspace_bytes_max(0) == 0);
  }
  if (bite_exec_options_init(nullptr) == 0) fail_row("exec_options_init(NULL) accepted");
  if (bite_fit_options_init(nullptr) == 0) fail_row("fit_options_init(NULL) accepted");
  if (bite_retained_bytes(nullptr) == 0) fail_row("retained_bytes(NULL) accepted");
  if (bite_engine_create(nullptr, 1) == 0) fail_row("engine_create(NULL) accepted");
  if (bite_deriv_engine_create(nullptr, 1) == 0) fail_row("deriv_engine_create(NULL) accepted");
  if (bite_engine_destroy(nullptr) != 0) fail_row("engine_destroy(NULL) must return 0");
  if (bite_deriv_engine_destroy(nullptr) != 0) fail_row("deriv_engine_destroy(NULL) must return 0");
  if (bite_fitter_destroy(nullptr) != 0) fail_row("fitter_destroy(NULL) must return 0");
  if (bite_stored_jk_destroy(nullptr) != 0) fail_row("stored_jk_destroy(NULL) must return 0");
  if (bite_point_potential_plan_destroy(nullptr) != 0) fail_row("plan_destroy(NULL) must return 0");
  if (bite_ecp_set_destroy(nullptr) != 0) fail_row("ecp_set_destroy(NULL) must return 0");
  if (bite_ecp_centers_destroy(nullptr) != 0) fail_row("ecp_centers_destroy(NULL) must return 0");
  {
    int64_t held = 0, peak = 0;
    if (bite_engine_workspace_bytes(nullptr, &held, &peak) == 0) fail_row("engine_workspace_bytes(NULL) accepted");
    if (bite_fitter_naux(nullptr, &held) == 0) fail_row("fitter_naux(NULL) accepted");
    if (bite_fitter_info(nullptr, nullptr) == 0) fail_row("fitter_info(NULL) accepted");
    if (bite_point_potential_plan_nbf(nullptr, &held) == 0) fail_row("plan_nbf(NULL) accepted");
    if (bite_point_potential_plan_memory_bytes(H().plan, nullptr) == 0) fail_row("plan_memory_bytes(out NULL) accepted");
  }
  {  // plan creation
    bite_point_potential_plan* p = nullptr;
    if (bite_point_potential_plan_create(&p, nullptr, &o) == 0) fail_row("plan_create(NULL basis) accepted");
    if (bite_point_potential_plan_create(nullptr, orb, &o) == 0) fail_row("plan_create(out NULL) accepted");
    for (int64_t b : {int64_t{-1}, kMin})
      if (bite_point_potential_plan_create_with_budget(&p, orb, b, &o) == 0) fail_row("plan budget negative accepted");
    for (int64_t b : {int64_t{0}, int64_t{1}, kMax}) {
      if (bite_point_potential_plan_create_with_budget(&p, orb, b, &o) != 0) fail_row("plan budget " + std::to_string(b) + " rejected");
      bite_point_potential_plan_destroy(p);
      p = nullptr;
    }
    bite_exec_options bad = o;
    bad.omega = kNaN;
    bad.nthreads = 5000;
    if (bite_point_potential_plan_create(&p, orb, &bad) == 0) fail_row("plan_create with bad options accepted");
  }
  {  // grid creation and accessors (W52 Q42)
    bite_point_potential_grid* gr = nullptr;
    const bite_point_potential_plan* pl = H().plan;
    if (bite_point_potential_grid_create(&gr, nullptr, 3, kGridPts, nullptr, 0, 0, &o) == 0) fail_row("grid_create(NULL plan) accepted");
    if (bite_point_potential_grid_create(nullptr, pl, 3, kGridPts, nullptr, 0, 0, &o) == 0) fail_row("grid_create(out NULL) accepted");
    for (int64_t b : {int64_t{-1}, kMin})
      if (bite_point_potential_grid_create(&gr, pl, 3, kGridPts, nullptr, 0, b, &o) == 0) fail_row("grid budget negative accepted");
    if (bite_point_potential_grid_create(&gr, pl, 3, kGridPts, nullptr, 5, 0, &o) == 0) fail_row("grid nhint without hint accepted");
    for (int64_t b : {int64_t{0}, int64_t{1}, kMax}) {
      if (bite_point_potential_grid_create(&gr, pl, 3, kGridPts, nullptr, 0, b, &o) != 0) fail_row("grid budget " + std::to_string(b) + " rejected");
      int64_t v = -1;
      if (bite_point_potential_grid_npts(gr, &v) != 0 || v != 3) fail_row("grid_npts wrong");
      if (bite_point_potential_grid_memory_bytes(gr, &v) != 0 || v <= 0) fail_row("grid_memory_bytes wrong");
      bite_point_potential_grid_destroy(gr);
      gr = nullptr;
    }
    int64_t v = 0;
    if (bite_point_potential_grid_npts(nullptr, &v) == 0) fail_row("grid_npts(NULL) accepted");
    if (bite_point_potential_grid_npts(H().grid, nullptr) == 0) fail_row("grid_npts(out NULL) accepted");
    if (bite_point_potential_grid_memory_bytes(nullptr, &v) == 0) fail_row("grid_memory_bytes(NULL) accepted");
    if (bite_point_potential_grid_memory_bytes(H().grid, nullptr) == 0) fail_row("grid_memory_bytes(out NULL) accepted");
    if (bite_point_potential_grid_destroy(nullptr) != 0) fail_row("grid_destroy(NULL) failed");
    bite_exec_options bad = o;
    bad.nthreads = 5000;
    if (bite_point_potential_grid_create(&gr, pl, 3, kGridPts, nullptr, 0, 0, &bad) == 0) fail_row("grid_create with bad options accepted");
  }
  {  // fitter and stored creation
    bite_fitter* f = nullptr;
    bite_fit_options fo;
    bite_fit_options_init(&fo);
    fo.exec.nthreads = 1;
    if (bite_fitter_create(&f, nullptr, &fo) == 0) fail_row("fitter_create(NULL aux) accepted");
    if (bite_fitter_create(nullptr, aux, &fo) == 0) fail_row("fitter_create(out NULL) accepted");
    for (int mt : {-1, 4097, INT_MAX, INT_MIN})
      if (bite_fitter_create_with_metric_threads(&f, aux, &fo, mt) != BITE_ERR_INVALID_ARGUMENT)
        fail_row("metric_threads " + std::to_string(mt) + " accepted");
    auto badopt = [&](const char* nm, auto&& mut) {
      bite_fit_options x = fo;
      mut(x);
      bite_fitter* g = nullptr;
      const int st = bite_fitter_create(&g, aux, &x);
      if (st == 0) fail_row(std::string("fitter_create ") + nm + " accepted");
      if (st != 0 && g) fail_row(std::string("fitter_create ") + nm + ": *out set");
      bite_fitter_destroy(g);
    };
    badopt("metric 5", [](bite_fit_options& x) { x.metric = 5; });
    badopt("metric -1", [](bite_fit_options& x) { x.metric = -1; });
    badopt("solver 9", [](bite_fit_options& x) { x.solver = 9; });
    badopt("solver -1", [](bite_fit_options& x) { x.solver = -1; });
    badopt("max_condition NaN", [](bite_fit_options& x) { x.max_condition = kNaN; });
    badopt("omega NaN", [](bite_fit_options& x) { x.exec.omega = kNaN; });
    for (double mc : {0.0, -1.0, 1.0, kInf, 1e300}) {
      bite_fit_options x = fo;
      x.max_condition = mc;
      bite_fitter* g = nullptr;
      const int st = bite_fitter_create(&g, aux, &x);
      if (st < 0 || st > 5) fail_row("fitter_create max_condition: invalid status");
      bite_fitter_destroy(g);
    }
    bite_stored_jk* s = nullptr;
    for (int64_t b : {int64_t{-1}, kMin})
      if (bite_stored_jk_create(&s, orb, b, &o) == 0) fail_row("stored_create budget negative accepted");
    if (bite_stored_jk_create(&s, orb, 0, &o) == 0) fail_row("stored_create budget 0 accepted");
    if (bite_stored_jk_create(&s, nullptr, 1 << 20, &o) == 0) fail_row("stored_create NULL basis accepted");
    if (bite_stored_jk_create(nullptr, orb, 1 << 20, &o) == 0) fail_row("stored_create out NULL accepted");
    const std::string tmp = (std::filesystem::temp_directory_path() / "bite_rob_stream.jk").string();
    for (int64_t b : {int64_t{0}, int64_t{1}, int64_t{-1}, kMin, int64_t{4095}}) {
      const int st = bite_stored_jk_create_streaming(&s, tmp.c_str(), orb, b, &o);
      if (st == 0) fail_row("stored_create_streaming buffer " + std::to_string(b) + " accepted");
      if (st < 0 || st > 5) fail_row("stored_create_streaming: invalid status");
      bite_stored_jk_destroy(s);
      s = nullptr;
      const int st2 = bite_stored_jk_open_streaming(&s, tmp.c_str(), orb, b, &o);
      if (st2 == 0) fail_row("stored_open_streaming buffer " + std::to_string(b) + " accepted");
      bite_stored_jk_destroy(s);
      s = nullptr;
    }
    for (const char* path : {static_cast<const char*>(nullptr), "", "/nonexistent/dir/f.jk"}) {
      if (bite_stored_jk_save(H().stored, path) == 0) fail_row("stored_save bad path accepted");
      if (bite_stored_jk_load(&s, path, orb, 1 << 20, &o) == 0) fail_row("stored_load bad path accepted");
      if (bite_stored_jk_open_streaming(&s, path, orb, 1 << 20, &o) == 0) fail_row("stored_open_streaming bad path accepted");
      if (bite_stored_jk_create_streaming(&s, path, orb, 1 << 20, &o) == 0) fail_row("stored_create_streaming bad path accepted");
    }
    std::error_code ec;
    std::filesystem::remove(tmp, ec);
    if (bite_stored_jk_bytes_needed(orb, nullptr, &o) == 0) fail_row("bytes_needed(out NULL) accepted");
    if (bite_stored_jk_bytes_needed(nullptr, &bytes, &o) == 0) fail_row("bytes_needed(NULL basis) accepted");
  }
  {  // 3c derivative bounds
    std::vector<double> pq(8), pqd(8), aq(8), aqd(8);
    const int64_t pairs[4] = {1, 0, 2, 1};
    auto call = [&](const bite_basis* ob, const int64_t* pr, int64_t np, const bite_basis* ax, int64_t pc, int64_t ac) {
      return bite_coulomb_3c_deriv_bounds(ob, pr, np, ax, pq.data(), pqd.data(), pc, aq.data(), aqd.data(), ac, &o);
    };
    if (call(orb, pairs, 2, aux, 8, 8) != 0) fail_row(std::string("deriv_bounds valid: ") + bite_last_error());
    if (call(orb, pairs, 2, aux, 1, 8) != BITE_ERR_BUFFER_TOO_SMALL) fail_row("deriv_bounds: pair capacity too small");
    if (call(orb, pairs, 2, aux, 8, 1) != BITE_ERR_BUFFER_TOO_SMALL) fail_row("deriv_bounds: aux capacity too small");
    if (call(orb, pairs, -1, aux, 8, 8) == 0) fail_row("deriv_bounds: npair -1 accepted");
    if (call(nullptr, pairs, 2, aux, 8, 8) == 0) fail_row("deriv_bounds: orb NULL accepted");
    if (call(orb, pairs, 2, nullptr, 8, 8) == 0) fail_row("deriv_bounds: aux NULL accepted");
    if (call(orb, nullptr, 2, aux, 8, 8) == 0) fail_row("deriv_bounds: pairs NULL accepted");
    if (call(orb, pairs, 2, aux, -1, 8) == 0) fail_row("deriv_bounds: capacity -1 accepted");
    const int64_t bad_pairs[2] = {99, 0};
    if (call(orb, bad_pairs, 1, aux, 8, 8) == 0) fail_row("deriv_bounds: shell out of range accepted");
    const int64_t neg_pairs[2] = {-1, 0};
    if (call(orb, neg_pairs, 1, aux, 8, 8) == 0) fail_row("deriv_bounds: negative shell accepted");
    if (call(H().orb_cart, pairs, 2, aux, 8, 8) == 0) fail_row("deriv_bounds: mixed angular accepted");
  }
  {  // callback form of the 3c Hessian
    struct U {
      int calls = 0;
      int ret = 0;
    } u;
    const int64_t sa_o[5] = {0, 0, 0, 1, 1}, sa_a[6] = {0, 0, 0, 0, 1, 1};
    std::vector<double> out(9 * 4);
    auto block = +[](void* user, int64_t ish, int64_t jsh, double* buf) -> int {
      U* uu = static_cast<U*>(user);
      ++uu->calls;
      int64_t a = 0, b = 0;
      bite_basis_shell_size(H().orb, ish, &a);
      bite_basis_shell_size(H().orb, jsh, &b);
      for (int64_t k = 0; k < a * b * M; ++k) buf[k] = 0.01 * static_cast<double>(k % 7);
      return uu->ret;
    };
    auto call = [&](bite_hessian_block_fn f, int64_t natom, int64_t nout, const int64_t* so) {
      return bite_coulomb_3c_hessian_general_cb(H().orb, so, aux, sa_a, natom, f, nullptr, 0, &u, out.data(), nout, &o);
    };
    if (call(block, 2, 36, sa_o) != 0) fail_row(std::string("hessian_general_cb valid: ") + bite_last_error());
    if (call(nullptr, 2, 36, sa_o) == 0) fail_row("hessian_general_cb: block NULL accepted");
    if (call(block, 2, 35, sa_o) != BITE_ERR_BUFFER_TOO_SMALL) fail_row("hessian_general_cb: output one short");
    if (call(block, 0, 36, sa_o) == 0) fail_row("hessian_general_cb: natom 0 accepted");
    if (call(block, 2, 36, nullptr) == 0) fail_row("hessian_general_cb: shell atoms NULL accepted");
    u.ret = 7;
    const int st = call(block, 2, 36, sa_o);
    if (st != BITE_ERR_INTERNAL) fail_row("hessian_general_cb: callback failure gives status " + std::to_string(st));
  }
  report_failures("remaining C functions");
}


// ---------------------------------------------------------------------------------------------------------------
// 7. lifetimes: handles that copy their basis survive its destruction; engines must not return stale blocks when a new
//    basis is allocated at the address of a destroyed one
TEST_CASE("robustness: handle lifetimes and recycled addresses") {
  const Watched watched("handle lifetimes and recycled addresses");
  H();
  use_default();
  bite_exec_options o;
  bite_exec_options_init(&o);
  o.nthreads = 1;
  const std::size_t nn = 169;
  std::vector<double> Dm(nn, 0.1), pts{0.3, 0.2, 0.5, 0.1, 0.4, 0.9};
  {  // plan, fitter and stored object own a copy of their basis
    bite_basis *ob = nullptr, *ax = nullptr;
    REQUIRE(BArgs{}.call(&ob) == 0);
    REQUIRE(aux_args().call(&ax) == 0);
    bite_point_potential_plan* plan = nullptr;
    bite_fitter* fit = nullptr;
    bite_stored_jk* st = nullptr;
    bite_fit_options fo;
    bite_fit_options_init(&fo);
    fo.exec.nthreads = 1;
    REQUIRE(bite_point_potential_plan_create(&plan, ob, &o) == 0);
    REQUIRE(bite_fitter_create(&fit, ax, &fo) == 0);
    REQUIRE(bite_stored_jk_create(&st, ob, int64_t{1} << 30, &o) == 0);
    std::vector<double> v0(2 * nn), v1(2 * nn), c0(20), c1(20), j0(nn), j1(nn);
    REQUIRE(bite_point_potential_plan_evaluate(plan, 2, pts.data(), v0.data(), 2 * nn, &o) == 0);
    REQUIRE(bite_fitter_fit(fit, ob, 1, Dm.data(), nn, c0.data(), 20, nullptr, 0) == 0);
    REQUIRE(bite_stored_jk_contract(st, 1, Dm.data(), nn, j0.data(), nn, nullptr, 0, 0, &o) == 0);
    bite_basis_destroy(ax);
    bite_basis* ob2 = nullptr;  // fitter and plan keep working with a new, equal basis
    REQUIRE(BArgs{}.call(&ob2) == 0);
    bite_basis_destroy(ob);
    std::vector<double> junk(1 << 12, 0.5);  // reuse the freed memory
    CHECK(bite_point_potential_plan_evaluate(plan, 2, pts.data(), v1.data(), 2 * nn, &o) == 0);
    CHECK(bite_fitter_fit(fit, ob2, 1, Dm.data(), nn, c1.data(), 20, nullptr, 0) == 0);
    CHECK(bite_stored_jk_contract(st, 1, Dm.data(), nn, j1.data(), nn, nullptr, 0, 0, &o) == 0);
    CHECK(std::memcmp(v0.data(), v1.data(), v0.size() * 8) == 0);
    CHECK(std::memcmp(c0.data(), c1.data(), c0.size() * 8) == 0);
    CHECK(std::memcmp(j0.data(), j1.data(), j0.size() * 8) == 0);
    bite_basis_destroy(ob2);
    bite_point_potential_plan_destroy(plan);
    bite_fitter_destroy(fit);
    bite_stored_jk_destroy(st);
  }
  {  // a grid shares its plan's state: usable after the plan (and the basis) are destroyed (W52 Q42; ASan in san.sh)
    bite_basis* ob = nullptr;
    REQUIRE(BArgs{}.call(&ob) == 0);
    bite_point_potential_plan* plan = nullptr;
    bite_point_potential_grid* full = nullptr;
    bite_point_potential_grid* none = nullptr;  // budget 0: every (pair, block) from the plan's pair data per call
    REQUIRE(bite_point_potential_plan_create(&plan, ob, &o) == 0);
    REQUIRE(bite_point_potential_grid_create(&full, plan, 2, pts.data(), nullptr, 0, INT64_MAX, &o) == 0);
    REQUIRE(bite_point_potential_grid_create(&none, plan, 2, pts.data(), nullptr, 0, 0, &o) == 0);
    const std::size_t n2 = 2 * 13;
    std::vector<double> F(n2), g0(n2), g1(n2), g2(n2);
    for (std::size_t k = 0; k < n2; ++k) F[k] = 0.1 + 0.01 * static_cast<double>(k % 7);
    REQUIRE(bite_point_potential_plan_contract(plan, 2, pts.data(), F.data(), n2, g0.data(), n2, &o) == 0);
    bite_point_potential_plan_destroy(plan);
    bite_basis_destroy(ob);
    std::vector<double> junk(1 << 14, 0.5);  // reuse the freed memory
    CHECK(bite_point_potential_grid_contract(full, F.data(), n2, g1.data(), n2, &o) == 0);
    CHECK(bite_point_potential_grid_contract(none, F.data(), n2, g2.data(), n2, &o) == 0);
    CHECK(std::memcmp(g0.data(), g1.data(), n2 * 8) == 0);
    CHECK(std::memcmp(g0.data(), g2.data(), n2 * 8) == 0);
    bite_point_potential_grid_destroy(full);
    bite_point_potential_grid_destroy(none);
  }
  {  // C++: the same
    PointPotentialPlan* plan = nullptr;
    std::vector<double> r0, r1;
    {
      const Basis tmp = orb_basis();
      ExecOptions one;
      one.nthreads = 1;
      plan = new PointPotentialPlan(tmp, false, one);
      r0 = point_potential(*plan, pts, one);
    }
    ExecOptions one;
    one.nthreads = 1;
    std::vector<double> junk(1 << 12, 0.5);
    r1 = point_potential(*plan, pts, one);
    CHECK(r0 == r1);
    delete plan;
  }
  {  // engines cache pair data by the address of a shell: a new basis at the old address must give new values
    bite_engine* e = nullptr;
    bite_deriv_engine* de = nullptr;
    REQUIRE(bite_engine_create(&e, 1) == 0);
    REQUIRE(bite_deriv_engine_create(&de, 1) == 0);
    int nbad = 0;
    for (int it = 0; it < 400; ++it) {
      BArgs a = BArgs{};
      a.exps[0] = 3.0 + 0.37 * it;
      a.exps[2] = 0.8 + 0.011 * it;
      a.exps[3] = 0.5 + 0.007 * it;
      bite_basis* b = nullptr;
      REQUIRE(a.call(&b) == 0);
      bite_engine* fresh = nullptr;
      bite_deriv_engine* dfresh = nullptr;
      REQUIRE(bite_engine_create(&fresh, 1) == 0);
      REQUIRE(bite_deriv_engine_create(&dfresh, 1) == 0);
      std::vector<double> x(4096), y(4096);
      int64_t nx = 0, ny = 0;
      for (int64_t i = 0; i < 3; ++i)
        for (int64_t j = 0; j <= i; ++j) {
          REQUIRE(bite_engine_overlap(e, b, i, b, j, x.data(), 4096, &nx) == 0);
          REQUIRE(bite_engine_overlap(fresh, b, i, b, j, y.data(), 4096, &ny) == 0);
          if (nx != ny || std::memcmp(x.data(), y.data(), nx * 8) != 0) ++nbad;
          REQUIRE(bite_engine_coulomb_2c(e, b, i, b, j, 0.0, x.data(), 4096, &nx) == 0);
          REQUIRE(bite_engine_coulomb_2c(fresh, b, i, b, j, 0.0, y.data(), 4096, &ny) == 0);
          if (nx != ny || std::memcmp(x.data(), y.data(), nx * 8) != 0) ++nbad;
          REQUIRE(bite_engine_coulomb_4c(e, b, i, b, j, b, i, b, j, 0.0, x.data(), 4096, &nx) == 0);
          REQUIRE(bite_engine_coulomb_4c(fresh, b, i, b, j, b, i, b, j, 0.0, y.data(), 4096, &ny) == 0);
          if (nx != ny || std::memcmp(x.data(), y.data(), nx * 8) != 0) ++nbad;
          REQUIRE(bite_deriv_engine_coulomb_2c(de, b, i, b, j, 0.0, x.data(), 4096, &nx) == 0);
          REQUIRE(bite_deriv_engine_coulomb_2c(dfresh, b, i, b, j, 0.0, y.data(), 4096, &ny) == 0);
          if (nx != ny || std::memcmp(x.data(), y.data(), nx * 8) != 0) ++nbad;
        }
      bite_engine_destroy(fresh);
      bite_deriv_engine_destroy(dfresh);
      bite_basis_destroy(b);
    }
    CHECK_MESSAGE(nbad == 0, "stale engine blocks after a basis was recycled at the same address: " << nbad);
    bite_engine_destroy(e);
    bite_deriv_engine_destroy(de);
  }
  report_failures("lifetimes");
}

}  // namespace
