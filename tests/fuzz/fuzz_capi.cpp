// libFuzzer harness of the public C API (W52 q19, docs/robustness.md). Build: -DBITE_BUILD_FUZZ=ON with
//   -DCMAKE_CXX_FLAGS="-fsanitize=address,undefined,fuzzer-no-link -fno-sanitize-recover=undefined -O1 -g"
// run:  bite_fuzz [corpus dir] -max_total_time=3600 -timeout=60 -rss_limit_mb=4096
//
// One input byte selects the target, the rest feeds a FuzzedDataProvider:
//   0  bite_basis_create from fuzzed arrays (every count and every value fuzzed; arrays are allocated with exactly the
//      declared length), then a set of drivers on whatever was created
//   1  fixed valid bases, fuzzed bite_exec_options and output capacities
//   2  fixed valid bases, fuzzed atom / shell / pair / charge lists and counts (arrays allocated to their count)
//   3  a StoredJK file with fuzzed bytes (load and open_streaming, then contract)
//   4  fuzzed basis-set and ECP text (parse_gaussian94, parse_gaussian94_ecp, make_basis, make_ecp)
//   5  engine / derivative engine blocks with fuzzed shell indices, capacities and omega
// The contract being tested: any input returns a status (never crashes, hangs or corrupts memory); arrays are always
// allocated to exactly the length the call declares, so an over-read is an ASan error.
#include <fuzzer/FuzzedDataProvider.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

#include "bite/basis_io.hpp"
#include "bite/bite.h"
#include "bite/bite.hpp"

namespace {

struct Fixed {
  bite_basis *orb = nullptr, *aux = nullptr;
  bite_stored_jk* stored = nullptr;
  std::string seed_file;
  Fixed() {
    const int l[5] = {0, 1, 2, 0, 1};
    const double c[15] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1.4, 0, 0, 1.4};
    const int np[5] = {2, 1, 1, 2, 1}, nc[5] = {1, 1, 1, 1, 1};
    const double ex[7] = {3.0, 0.6, 0.8, 0.5, 1.2, 0.3, 0.4}, co[7] = {0.6, 0.5, 1, 1, 0.7, 0.4, 1};
    if (bite_basis_create(&orb, 5, l, c, np, nc, ex, 7, co, 7, 1, 0)) std::abort();
    const int la[6] = {0, 1, 2, 3, 0, 1};
    const double ca[18] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1.4, 0, 0, 1.4};
    const int npa[6] = {1, 1, 1, 1, 1, 1};
    const double exa[6] = {4.0, 1.0, 0.7, 0.6, 2.0, 0.6}, coa[6] = {1, 1, 1, 1, 1, 1};
    if (bite_basis_create(&aux, 6, la, ca, npa, npa, exa, 6, coa, 6, 1, 0)) std::abort();
    bite_exec_options o;
    bite_exec_options_init(&o);
    o.nthreads = 1;
    if (bite_stored_jk_create(&stored, orb, int64_t{1} << 30, &o)) std::abort();
    seed_file = (std::filesystem::temp_directory_path() / ("bite_fuzz_seed_" + std::to_string(getpid_()) + ".jk")).string();
    bite_stored_jk_save(stored, seed_file.c_str());
  }
  static long getpid_() {
    std::ifstream f("/proc/self/stat");
    long p = 0;
    f >> p;
    return p;
  }
};
Fixed& F() {
  static Fixed f;
  return f;
}

double dbl(FuzzedDataProvider& p) {
  switch (p.ConsumeIntegralInRange<int>(0, 9)) {
    case 0: return std::numeric_limits<double>::quiet_NaN();
    case 1: return std::numeric_limits<double>::infinity();
    case 2: return -std::numeric_limits<double>::infinity();
    case 3: return 0.0;
    case 4: return -1.0;
    case 5: return p.ConsumeFloatingPoint<double>();
    default: return p.ConsumeFloatingPointInRange<double>(-3.0, 3.0);
  }
}
double pos(FuzzedDataProvider& p) {  // exponent-like
  switch (p.ConsumeIntegralInRange<int>(0, 11)) {
    case 0: return std::numeric_limits<double>::quiet_NaN();
    case 1: return std::numeric_limits<double>::infinity();
    case 2: return 0.0;
    case 3: return -0.5;
    case 4: return p.ConsumeFloatingPoint<double>();
    default: return p.ConsumeFloatingPointInRange<double>(0.02, 20.0);
  }
}
int64_t cnt(FuzzedDataProvider& p, int64_t truthful) {  // a count: mostly the right one
  switch (p.ConsumeIntegralInRange<int>(0, 11)) {
    case 0: return -1;
    case 1: return 0;
    case 2: return truthful + 1;
    case 3: return truthful - 1;
    case 4: return p.ConsumeIntegral<int64_t>();
    case 5: return std::numeric_limits<int64_t>::max();
    case 6: return std::numeric_limits<int64_t>::min();
    default: return truthful;
  }
}
std::vector<double> arr(FuzzedDataProvider& p, int64_t n, bool special = true) {
  if (n < 0 || n > (1 << 20)) n = 0;
  std::vector<double> v(static_cast<std::size_t>(n));
  for (double& x : v) x = special ? dbl(p) : p.ConsumeFloatingPointInRange<double>(-1.0, 1.0);
  return v;
}
std::vector<int64_t> iarr(FuzzedDataProvider& p, int64_t n, int64_t hi) {
  if (n < 0 || n > (1 << 16)) n = 0;
  std::vector<int64_t> v(static_cast<std::size_t>(n));
  for (int64_t& x : v) {
    switch (p.ConsumeIntegralInRange<int>(0, 9)) {
      case 0: x = -1; break;
      case 1: x = hi; break;
      case 2: x = std::numeric_limits<int64_t>::max(); break;
      case 3: x = std::numeric_limits<int64_t>::min(); break;
      default: x = p.ConsumeIntegralInRange<int64_t>(0, hi > 0 ? hi - 1 : 0);
    }
  }
  return v;
}
bite_exec_options opts(FuzzedDataProvider& p) {
  bite_exec_options o;
  bite_exec_options_init(&o);
  o.nthreads = 1;
  switch (p.ConsumeIntegralInRange<int>(0, 5)) {
    case 0: o.omega = dbl(p); break;
    case 1: o.screening = p.ConsumeIntegral<int>(); break;
    case 2: o.threshold = dbl(p); break;
    case 3: o.buffer_bytes = p.ConsumeIntegral<int64_t>(); break;
    case 4: o.buffer_bytes = p.ConsumeIntegralInRange<int64_t>(0, 3); break;
    default: break;
  }
  if (p.ConsumeBool()) {
    const int t = p.ConsumeIntegral<int>();
    o.nthreads = (t >= 3 && t <= 4096) ? t % 3 : t;  // do not start thousands of threads
  }
  return o;
}
int64_t cap(FuzzedDataProvider& p, int64_t want) {  // output capacity: usually enough
  switch (p.ConsumeIntegralInRange<int>(0, 7)) {
    case 0: return 0;
    case 1: return want - 1;
    case 2: return -1;
    case 3: return p.ConsumeIntegralInRange<int64_t>(0, 200);
    default: return want;
  }
}
std::vector<double> outbuf(int64_t n) { return std::vector<double>(n > 0 && n < (int64_t{1} << 22) ? static_cast<std::size_t>(n) : 0); }

void check(int st) {
  if (st < 0 || st > 5) {
    std::fprintf(stderr, "invalid status %d\n", st);
    std::abort();
  }
  if (st != 0 && !*bite_last_error()) {
    std::fprintf(stderr, "status %d without message\n", st);
    std::abort();
  }
}

// ---- 0: fuzzed basis arrays ------------------------------------------------------------------------------------
void run_drivers(FuzzedDataProvider& p, const bite_basis* b) {
  int64_t nbf = 0, nsh = 0;
  bite_basis_nbf(b, &nbf);
  bite_basis_nshell(b, &nsh);
  int maxl = 0;
  for (int64_t i = 0; i < nsh; ++i) {
    int l = 0;
    bite_basis_shell_l(b, i, &l);
    maxl = l > maxl ? l : maxl;
  }
  if (nbf > 40 || maxl > 6) return;
  const bite_exec_options o = opts(p);
  auto need = [&](int64_t n) { return cap(p, n); };
  {
    auto out = outbuf(need(nbf * nbf));
    check(bite_overlap(b, out.data(), static_cast<int64_t>(out.size()), &o));
    check(bite_kinetic(b, out.data(), static_cast<int64_t>(out.size()), &o));
    check(bite_coulomb_2c(b, out.data(), static_cast<int64_t>(out.size()), &o));
  }
  {
    const int64_t nq = p.ConsumeIntegralInRange<int64_t>(0, 3);
    auto q = arr(p, nq), x = arr(p, 3 * nq);
    auto out = outbuf(need(nbf * nbf));
    check(bite_nuclear(b, nq, q.data(), x.data(), out.data(), static_cast<int64_t>(out.size()), &o));
    auto org = arr(p, 3);
    const int order = p.ConsumeIntegralInRange<int>(-1, 5);
    int64_t nc = 0;
    if (bite_multipole_ncomp(order, &nc) == 0) {
      auto o2 = outbuf(need(nc * nbf * nbf));
      check(bite_multipole(b, org.data(), order, o2.data(), static_cast<int64_t>(o2.size()), &o));
    }
  }
  {
    const int64_t np = p.ConsumeIntegralInRange<int64_t>(0, 3);
    auto xyz = arr(p, 3 * np);
    const int deriv = p.ConsumeIntegralInRange<int>(-1, 4);
    auto out = outbuf(need(35 * np * nbf));
    check(bite_ao_values(b, np, xyz.data(), deriv, out.data(), static_cast<int64_t>(out.size()), &o));
    auto o2 = outbuf(need(np * nbf * nbf));
    check(bite_point_potential(b, np, xyz.data(), o2.data(), static_cast<int64_t>(o2.size()), &o));
  }
  if (maxl <= 4 && nbf <= 24) {
    auto out = outbuf(need(nbf * nbf * nbf));
    check(bite_coulomb_3c(b, b, out.data(), static_cast<int64_t>(out.size()), &o));
    auto D = arr(p, nbf * nbf, false);
    auto J = outbuf(need(nbf * nbf)), K = outbuf(need(nbf * nbf));
    check(bite_build_jk(b, 1, D.data(), static_cast<int64_t>(D.size()), J.data(), static_cast<int64_t>(J.size()), K.data(), static_cast<int64_t>(K.size()), &o));
    auto g = outbuf(need(nbf * nbf));
    check(bite_coulomb_matrix_ri(b, b, 1, D.data(), static_cast<int64_t>(D.size()), g.data(), static_cast<int64_t>(g.size()), &o));
    bite_fitter* f = nullptr;
    bite_fit_options fo;
    bite_fit_options_init(&fo);
    fo.exec = o;
    fo.solver = p.ConsumeIntegralInRange<int>(-1, 3);
    fo.max_condition = dbl(p);
    fo.conserve_charge = p.ConsumeBool();
    const int fst = bite_fitter_create(&f, b, &fo);
    check(fst);
    if (fst == 0) {
      auto c = outbuf(nbf);
      check(bite_fitter_fit(f, b, 1, D.data(), static_cast<int64_t>(D.size()), c.data(), static_cast<int64_t>(c.size()), nullptr, 0));
    }
    bite_fitter_destroy(f);
  }
  if (maxl <= 3 && nbf <= 12) {
    auto out = outbuf(need(nbf * nbf * nbf * nbf));
    check(bite_coulomb_4c(b, out.data(), static_cast<int64_t>(out.size()), &o));
    const int64_t natom = p.ConsumeIntegralInRange<int64_t>(-1, 3);
    auto sa = iarr(p, nsh, natom);
    auto W = arr(p, nbf * nbf, false);
    auto g = outbuf(need(3 * (natom > 0 ? natom : 0)));
    check(bite_overlap_gradient(b, sa.data(), natom, W.data(), static_cast<int64_t>(W.size()), g.data(), static_cast<int64_t>(g.size()), &o));
    auto h = outbuf(need(9 * natom * natom));
    check(bite_overlap_hessian(b, sa.data(), natom, W.data(), static_cast<int64_t>(W.size()), h.data(), static_cast<int64_t>(h.size()), &o));
  }
  {  // engines on the created basis
    bite_engine* e = nullptr;
    int sph = 0;
    bite_basis_is_spherical(b, &sph);
    if (bite_engine_create(&e, p.ConsumeBool() ? sph : !sph) == 0) {
      auto out = outbuf(need(2000));
      int64_t nw = 0;
      check(bite_engine_overlap(e, b, p.ConsumeIntegralInRange<int64_t>(-1, nsh), b, p.ConsumeIntegralInRange<int64_t>(-1, nsh), out.data(), static_cast<int64_t>(out.size()), &nw));
      check(bite_engine_coulomb_2c(e, b, p.ConsumeIntegralInRange<int64_t>(-1, nsh), b, p.ConsumeIntegralInRange<int64_t>(-1, nsh), dbl(p), out.data(), static_cast<int64_t>(out.size()), &nw));
    }
    bite_engine_destroy(e);
  }
}

void target_basis(FuzzedDataProvider& p) {
  int64_t nshell = p.ConsumeIntegralInRange<int>(0, 6);
  std::vector<int> l, np, nc;
  std::vector<double> ctr, ex, co;
  int64_t sum_np = 0, sum_co = 0;
  for (int64_t i = 0; i < nshell; ++i) {
    const int li = p.ConsumeBool() ? p.ConsumeIntegralInRange<int>(0, 3) : p.ConsumeIntegralInRange<int>(-3, 13);
    const int npi = p.ConsumeBool() ? p.ConsumeIntegralInRange<int>(1, 3) : p.ConsumeIntegralInRange<int>(-2, 5);
    const int nci = p.ConsumeBool() ? p.ConsumeIntegralInRange<int>(1, 2) : p.ConsumeIntegralInRange<int>(-2, 4);
    l.push_back(li);
    np.push_back(npi);
    nc.push_back(nci);
    for (int k = 0; k < 3; ++k) ctr.push_back(dbl(p));
    const int ne = npi > 0 && npi < 100 ? npi : 0;
    for (int k = 0; k < ne; ++k) ex.push_back(pos(p));
    sum_np += npi;
    const int64_t nco = static_cast<int64_t>(npi) * nci;
    sum_co += nco;
    for (int64_t k = 0; k < (nco > 0 && nco < 400 ? nco : 0); ++k) co.push_back(dbl(p));
  }
  // declared lengths: truthful (so that the arrays can be allocated to exactly that), or fuzzed
  int64_t nexp = ex.size(), nco = co.size();
  if (p.ConsumeIntegralInRange<int>(0, 5) == 0) nexp = cnt(p, sum_np);
  if (p.ConsumeIntegralInRange<int>(0, 5) == 0) nco = cnt(p, sum_co);
  // allocate to the declared length (a lie that exceeds what we have: pad, so that over-reads stay inside the array
  // only if the library believes the lie: it must not)
  std::vector<double> exa = ex, coa = co;
  if (nexp > static_cast<int64_t>(exa.size()) && nexp < (1 << 16)) exa.resize(static_cast<std::size_t>(nexp), 1.0);
  if (nco > static_cast<int64_t>(coa.size()) && nco < (1 << 16)) coa.resize(static_cast<std::size_t>(nco), 1.0);
  if (nexp >= 0 && nexp < static_cast<int64_t>(exa.size())) exa.resize(static_cast<std::size_t>(nexp));
  if (nco >= 0 && nco < static_cast<int64_t>(coa.size())) coa.resize(static_cast<std::size_t>(nco));
  const int64_t nsh_decl = p.ConsumeIntegralInRange<int>(0, 8) == 0 ? cnt(p, nshell) : nshell;
  const bool huge_lie = nsh_decl > nshell + 8;  // arrays cannot be allocated to that: pass NULL (an error, not a read)
  if (huge_lie) {
    bite_basis* hb = nullptr;
    check(bite_basis_create(&hb, nsh_decl, nullptr, nullptr, nullptr, nullptr, nullptr, nexp, nullptr, nco, 1, 0));
    if (hb) std::abort();
    return;
  }
  if (nsh_decl > nshell && nsh_decl < (1 << 12)) {  // pad the per-shell arrays to the declared count
    l.resize(nsh_decl, 0), np.resize(nsh_decl, 1), nc.resize(nsh_decl, 1), ctr.resize(3 * nsh_decl, 0.0);
  }
  if (nsh_decl >= 0 && nsh_decl < nshell) {
    l.resize(nsh_decl), np.resize(nsh_decl), nc.resize(nsh_decl), ctr.resize(3 * nsh_decl);
  }
  bite_basis* b = nullptr;
  const int st = bite_basis_create(&b, nsh_decl, l.empty() ? nullptr : l.data(), ctr.empty() ? nullptr : ctr.data(),
                                   np.empty() ? nullptr : np.data(), nc.empty() ? nullptr : nc.data(),
                                   exa.empty() ? nullptr : exa.data(), nexp, coa.empty() ? nullptr : coa.data(), nco,
                                   p.ConsumeIntegralInRange<int>(-1, 2), p.ConsumeIntegralInRange<int>(-1, 3));
  check(st);
  if (st != 0 && b) std::abort();
  if (st == 0) run_drivers(p, b);
  bite_basis_destroy(b);
}

// ---- 1: options and capacities on fixed bases --------------------------------------------------------------------
void target_opts(FuzzedDataProvider& p) {
  Fixed& f = F();
  const bite_exec_options o = opts(p);
  const bite_exec_options* po = p.ConsumeIntegralInRange<int>(0, 9) == 0 ? nullptr : &o;
  const int64_t n = 13, m = 20;
  auto D = arr(p, p.ConsumeBool() ? n * n : cnt(p, n * n), false);
  auto out = [&](int64_t want) { return outbuf(cap(p, want)); };
  switch (p.ConsumeIntegralInRange<int>(0, 11)) {
    case 0: { auto x = out(n * n); check(bite_overlap(f.orb, x.data(), x.size(), po)); break; }
    case 1: { auto x = out(m * m); check(bite_coulomb_2c(f.aux, x.data(), x.size(), po)); break; }
    case 2: { auto x = out(n * n * m); check(bite_coulomb_3c(f.orb, f.aux, x.data(), x.size(), po)); break; }
    case 3: { auto x = out(n * n * n * n); check(bite_coulomb_4c(f.orb, x.data(), x.size(), po)); break; }
    case 4: {
      auto J = out(n * n), K = out(n * n);
      check(bite_build_jk(f.orb, p.ConsumeIntegralInRange<int64_t>(-1, 2), D.data(), D.size(), J.data(), J.size(), K.data(), K.size(), po));
      break;
    }
    case 5: {
      auto g = out(m);
      check(bite_contract_3c_density(f.orb, f.aux, p.ConsumeIntegralInRange<int>(-1, 2), 1, D.data(), D.size(), g.data(), g.size(), po));
      break;
    }
    case 6: {
      auto c = out(m);
      bite_fit_options fo;
      bite_fit_options_init(&fo);
      if (po) fo.exec = *po;
      fo.metric = p.ConsumeIntegralInRange<int>(-1, 2);
      fo.solver = p.ConsumeIntegralInRange<int>(-1, 3);
      fo.max_condition = dbl(p);
      check(bite_fit_density(f.orb, f.aux, 1, D.data(), D.size(), c.data(), c.size(), nullptr, 0, &fo));
      break;
    }
    case 7: {
      auto x = out(n * n);
      std::vector<double> xyz = arr(p, 6);
      check(bite_stored_jk_contract(f.stored, 1, D.data(), D.size(), x.data(), x.size(), nullptr, 0, p.ConsumeBool(), po));
      break;
    }
    case 8: {
      std::vector<double> xyz = arr(p, 9);
      auto x = out(3 * n * n);
      check(bite_point_potential(f.orb, 3, xyz.data(), x.data(), x.size(), po));
      break;
    }
    case 9: {
      std::vector<double> xyz = arr(p, 9);
      const int deriv = p.ConsumeIntegralInRange<int>(-1, 4);
      auto x = out(35 * 3 * n);
      check(bite_ao_values(f.orb, 3, xyz.data(), deriv, x.data(), x.size(), po));
      break;
    }
    case 10: {
      int64_t bytes = 0;
      check(bite_workspace_bytes(p.ConsumeIntegralInRange<int>(-1, 10), p.ConsumeBool() ? f.orb : nullptr, f.aux, po, p.ConsumeIntegral<int64_t>(), p.ConsumeIntegral<int>(), p.ConsumeIntegral<int>(), nullptr, &bytes));
      break;
    }
    default: {
      check(bite_set_workspace_bytes_max(p.ConsumeIntegral<int64_t>() % (int64_t{1} << 20)));
      auto x = out(n * n);
      check(bite_overlap(f.orb, x.data(), x.size(), po));
      bite_set_workspace_bytes_max(0);
    }
  }
}

// ---- 2: atom / shell / pair / charge lists ----------------------------------------------------------------------
void target_lists(FuzzedDataProvider& p) {
  Fixed& f = F();
  const bite_exec_options o = opts(p);
  const int64_t n = 13, m = 20;
  const int64_t natom = p.ConsumeIntegralInRange<int64_t>(-1, 4);
  auto sao = iarr(p, 5, natom), saa = iarr(p, 6, natom);
  const int64_t nq = p.ConsumeIntegralInRange<int64_t>(0, 4);
  auto q = arr(p, nq), xyz = arr(p, 3 * nq);
  auto qa = iarr(p, nq, natom);
  const int64_t nl = p.ConsumeIntegralInRange<int64_t>(0, 4);
  auto atoms = iarr(p, nl, natom);
  auto D = arr(p, n * n, false), c = arr(p, m, false);
  const bool null_sa = p.ConsumeIntegralInRange<int>(0, 9) == 0;
  auto out = [&](int64_t want) { return outbuf(cap(p, want)); };
  const int64_t* sa = null_sa ? nullptr : sao.data();
  switch (p.ConsumeIntegralInRange<int>(0, 11)) {
    case 0: { auto x = out(3 * natom); check(bite_nuclear_gradient(f.orb, sa, natom, nq, q.data(), xyz.data(), p.ConsumeBool() ? qa.data() : nullptr, D.data(), D.size(), x.data(), x.size(), &o)); break; }
    case 1: { auto x = out(9 * natom * natom); check(bite_nuclear_hessian(f.orb, sa, natom, nq, q.data(), xyz.data(), qa.data(), D.data(), D.size(), x.data(), x.size(), &o)); break; }
    case 2: { auto x = out(3 * nl * n * n); check(bite_nuclear_deriv_atoms(f.orb, sa, natom, nq, q.data(), xyz.data(), qa.data(), atoms.data(), nl, x.data(), x.size(), &o)); break; }
    case 3: { auto x = out(3 * natom); check(bite_coulomb_3c_gradient(f.orb, sa, f.aux, saa.data(), natom, D.data(), D.size(), c.data(), c.size(), x.data(), x.size(), &o)); break; }
    case 4: { auto x = out(9 * natom * natom); check(bite_coulomb_2c_hessian(f.aux, saa.data(), natom, c.data(), c.size(), c.data(), c.size(), x.data(), x.size(), &o)); break; }
    case 5: { auto x = out(3 * nl * n * n); check(bite_multipole_deriv_atoms(f.orb, sa, natom, arr(p, 3).data(), p.ConsumeIntegralInRange<int>(-1, 5), atoms.data(), nl, x.data(), x.size(), &o)); break; }
    case 6: {
      auto J = out(nl * 3 * n * n), K = out(nl * 3 * n * n);
      check(bite_coulomb_4c_deriv_jk(f.orb, sa, natom, 1, D.data(), D.size(), atoms.data(), nl, J.data(), J.size(), K.data(), K.size(), &o));
      break;
    }
    case 7: {
      auto x = out(3 * nl * m);
      check(bite_coulomb_3c_deriv_atoms_density(f.orb, sa, f.aux, saa.data(), natom, 1, D.data(), D.size(), atoms.data(), nl, x.data(), x.size(), &o));
      break;
    }
    case 8: {
      const int64_t np = p.ConsumeIntegralInRange<int64_t>(-1, 3);
      auto pairs = iarr(p, 2 * (np > 0 ? np : 0), 5);
      int64_t nd = 0;
      check(bite_pair_blocks_size(f.orb, f.aux, pairs.data(), np, &nd));
      auto x = out(nd);
      check(bite_coulomb_3c_pairs(f.orb, f.aux, pairs.data(), np, x.data(), x.size(), &o));
      break;
    }
    case 9: {
      const int64_t ns = p.ConsumeIntegralInRange<int64_t>(-1, 3);
      auto sh = iarr(p, ns > 0 ? ns : 0, 5);
      auto x = out(40 * n);
      check(bite_ao_values_subset(f.orb, ns, sh.data(), 2, arr(p, 6).data(), p.ConsumeIntegralInRange<int>(0, 3), x.data(), x.size(), &o));
      break;
    }
    case 10: {
      const int64_t np = p.ConsumeIntegralInRange<int64_t>(-1, 4);
      auto pairs = iarr(p, 2 * (np > 0 ? np : 0), 5);
      auto pq = outbuf(cap(p, 4)), pqd = outbuf(static_cast<int64_t>(pq.size())), aq = outbuf(cap(p, 6)),
           aqd = outbuf(static_cast<int64_t>(aq.size()));  // one capacity for each pair
      (void)0;
      check(bite_coulomb_3c_deriv_bounds(f.orb, pairs.data(), np, f.aux, pq.data(), pqd.data(), pq.size(), aq.data(), aqd.data(), aq.size(), &o));
      break;
    }
    default: {
      auto x = out(9 * natom * natom);
      auto Da = arr(p, n * n, false), Db = arr(p, n * n, false);
      check(bite_coulomb_4c_hessian(f.orb, sa, natom, 1, Da.data(), Da.size(), Db.data(), Db.size(), c.data(), 1, c.data(), 1, x.data(), x.size(), &o));
    }
  }
}

// ---- 3: StoredJK file --------------------------------------------------------------------------------------------
void target_file(FuzzedDataProvider& p) {
  Fixed& f = F();
  const std::string path = "/dev/shm/bite_fuzz_" + std::to_string(Fixed::getpid_()) + ".jk";
  std::string bytes = p.ConsumeRemainingBytesAsString();
  if (!bytes.empty() && bytes[0] == 'S') {  // 'S' prefix: patch a valid file, so that the mutator reaches deep
    std::ifstream in(f.seed_file, std::ios::binary);
    std::string good((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    for (std::size_t i = 1; i + 1 < bytes.size(); i += 2) good[static_cast<unsigned char>(bytes[i]) * 7 % good.size()] = bytes[i + 1];
    bytes = good;
  }
  { std::ofstream o(path, std::ios::binary | std::ios::trunc); o.write(bytes.data(), static_cast<std::streamsize>(bytes.size())); }
  bite_exec_options o;
  bite_exec_options_init(&o);
  o.nthreads = 1;
  std::vector<double> D(169, 0.1), J(169), K(169);
  for (int mode = 0; mode < 2; ++mode) {
    bite_stored_jk* s = nullptr;
    const int st = mode == 0 ? bite_stored_jk_load(&s, path.c_str(), f.orb, int64_t{1} << 30, &o)
                             : bite_stored_jk_open_streaming(&s, path.c_str(), f.orb, int64_t{1} << 20, &o);
    check(st);
    if (st == 0) check(bite_stored_jk_contract(s, 1, D.data(), 169, J.data(), 169, K.data(), 169, 0, &o));
    bite_stored_jk_destroy(s);
  }
  std::remove(path.c_str());
}

// ---- 4: text parsers ---------------------------------------------------------------------------------------------
void target_text(FuzzedDataProvider& p) {
  const int which = p.ConsumeIntegralInRange<int>(0, 2);
  const std::string text = p.ConsumeRemainingBytesAsString();
  try {
    if (which == 0 || which == 2) {
      const bite::BasisSet set = bite::parse_gaussian94(text);
      const std::vector<bite::Atom> atoms{{1, {0, 0, 0}}, {8, {0, 0, 1.8}}, {37, {0, 2, 0}}};
      if (set.has_element(1) && set.has_element(8)) {
        const bite::Basis b = bite::make_basis(std::span<const bite::Atom>(atoms.data(), 2), set, bite::Angular::Spherical);
        if (b.nbf() < 40) (void)bite::overlap(b, bite::ExecOptions{.nthreads = 1});
      }
    }
    if (which == 1 || which == 2) {
      const bite::EcpSet es = bite::parse_gaussian94_ecp(text);
      const std::vector<bite::Atom> atoms{{37, {0, 0, 0}}, {53, {0, 0, 2.5}}, {1, {0, 1, 0}}};
      (void)bite::make_ecp(atoms, es);
    }
  } catch (const std::runtime_error&) {
  } catch (const std::invalid_argument&) {
  } catch (const std::out_of_range&) {
  } catch (const std::length_error&) {
  } catch (const std::bad_alloc&) {
  }
}

// ---- 5: engines --------------------------------------------------------------------------------------------------
void target_engine(FuzzedDataProvider& p) {
  Fixed& f = F();
  bite_engine* e = nullptr;
  bite_deriv_engine* de = nullptr;
  if (bite_engine_create(&e, p.ConsumeIntegralInRange<int>(0, 1) ? 1 : 0)) return;
  if (bite_deriv_engine_create(&de, 1)) return;
  const int64_t nsh = 5;
  for (int k = 0; k < 6 && p.remaining_bytes() > 8; ++k) {
    auto idx = [&] { return p.ConsumeBool() ? p.ConsumeIntegralInRange<int64_t>(0, nsh - 1) : p.ConsumeIntegral<int64_t>(); };
    auto out = outbuf(cap(p, 400));
    int64_t nw = 0;
    const bite_basis* ba = p.ConsumeIntegralInRange<int>(0, 9) == 0 ? nullptr : f.orb;
    switch (p.ConsumeIntegralInRange<int>(0, 7)) {
      case 0: check(bite_engine_overlap(e, ba, idx(), f.orb, idx(), out.data(), out.size(), p.ConsumeBool() ? &nw : nullptr)); break;
      case 1: check(bite_engine_coulomb_2c(e, ba, idx(), f.orb, idx(), dbl(p), out.data(), out.size(), &nw)); break;
      case 2: check(bite_engine_coulomb_3c(e, ba, idx(), f.orb, idx(), f.aux, p.ConsumeIntegralInRange<int64_t>(-1, 6), dbl(p), out.data(), out.size(), &nw)); break;
      case 3: check(bite_engine_coulomb_4c(e, ba, idx(), f.orb, idx(), f.orb, idx(), f.orb, idx(), dbl(p), out.data(), out.size(), &nw)); break;
      case 4: {
        const int64_t nq = p.ConsumeIntegralInRange<int64_t>(0, 3);
        auto q = arr(p, nq), x = arr(p, 3 * nq);
        check(bite_engine_nuclear(e, ba, idx(), f.orb, idx(), p.ConsumeBool() ? nq : -1, q.data(), x.data(), out.data(), out.size(), &nw));
        break;
      }
      case 5: check(bite_deriv_engine_coulomb_2c(de, ba, idx(), f.orb, idx(), dbl(p), out.data(), out.size(), &nw)); break;
      case 6: check(bite_deriv_engine_coulomb_4c(de, ba, idx(), f.orb, idx(), f.orb, idx(), f.orb, idx(), dbl(p), out.data(), out.size(), &nw)); break;
      default: {
        auto org = arr(p, 3);
        check(bite_engine_multipole(e, ba, idx(), f.orb, idx(), org.data(), p.ConsumeIntegralInRange<int>(-1, 6), out.data(), out.size(), &nw));
      }
    }
  }
  bite_engine_destroy(e);
  bite_deriv_engine_destroy(de);
}

}  // namespace

extern "C" int LLVMFuzzerInitialize(int*, char***) {
  F();
  return 0;
}

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  if (size < 2) return 0;
  FuzzedDataProvider p(data, size);
  switch (p.ConsumeIntegralInRange<int>(0, 5)) {
    case 0: target_basis(p); break;
    case 1: target_opts(p); break;
    case 2: target_lists(p); break;
    case 3: target_file(p); break;
    case 4: target_text(p); break;
    default: target_engine(p);
  }
  return 0;
}
