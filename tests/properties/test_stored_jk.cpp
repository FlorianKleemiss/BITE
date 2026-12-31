// StoredJK (bite/stored_jk.hpp): agreement with build_jk, screening, difference densities, thread
// independence, the memory budget, and the save / load file checks.
#include <doctest.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <csignal>
#include <fcntl.h>
#include <pthread.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

#include "common/contracted.hpp"
#include "common/molecules.hpp"
#include "common/random_shells.hpp"
#include "bite/bite.hpp"
#include "bite/stored_jk.hpp"
#include "drivers/stored_jk_impl.hpp"

using namespace bite;
using namespace bite::testing;

namespace {

constexpr std::size_t kBig = std::size_t{1} << 34;

ExecOptions opts(double omega = 0.0, bool nsk = false) {
  ExecOptions o;
  o.omega = omega;
  o.nonsymmetric_k = nsk;
  return o;
}

StoredJK make(const Basis& b, const ExecOptions& o) {
  std::string why;
  auto s = StoredJK::create(b, o, kBig, &why);
  REQUIRE_MESSAGE(s.has_value(), why);
  return std::move(*s);
}

JKResult run(const StoredJK& s, const Vec& D, bool wj, bool wk, const ExecOptions& o) {
  const std::size_t n2 = s.nbf() * s.nbf(), nd = D.size() / n2;
  JKResult r;
  if (wj) r.J.assign(nd * n2, 0.0);
  if (wk) r.K.assign(nd * n2, 0.0);
  s.contract(nd, D.data(), wj ? r.J.data() : nullptr, wk ? r.K.data() : nullptr, o);
  return r;
}

Vec cat(const Vec& a, const Vec& b) {
  Vec r = a;
  r.insert(r.end(), b.begin(), b.end());
  return r;
}

bool exactly_symmetric(const Vec& M, std::size_t n) {
  for (std::size_t d = 0; d < M.size() / (n * n); ++d)
    for (std::size_t a = 0; a < n; ++a)
      for (std::size_t b = 0; b < a; ++b)
        if (M[d * n * n + a * n + b] != M[d * n * n + b * n + a]) return false;
  return true;
}

double max_diff(const Vec& a, const Vec& b) {
  double d = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) d = std::max(d, std::fabs(a[i] - b[i]));
  return d;
}

/// documented bound nbf^2 * tau * max(1, max|D|)
double bound(const Basis& b, double tau, const Vec& D) {
  const double n = static_cast<double>(b.nbf());
  return n * n * tau * std::max(1.0, max_abs(D));
}

/// every mode of build_jk against the stored object for one basis and omega
void check_against_build_jk(const Basis& orb, double omega, std::uint64_t seed) {
  const StoredJK s = make(orb, opts(omega));
  const std::size_t n = orb.nbf();
  const Vec Dsym = cat(random_density(orb, seed), random_density(orb, seed + 1));
  const Vec Dns = cat(random_density(orb, seed + 2, false), random_density(orb, seed + 3, false));
  for (const Vec* D : {&Dsym, &Dns})
    for (bool nsk : {false, true}) {
      const ExecOptions o = opts(omega, nsk);
      INFO("omega " << omega << (D == &Dsym ? " symmetric" : " non-symmetric") << " nsk " << nsk);
      const JKResult ref = build_jk(orb, *D, true, true, o);
      const JKResult x = run(s, *D, true, true, o);
      CHECK(rel_err(x.J, ref.J) <= 1e-12);
      CHECK(rel_err(x.K, ref.K) <= 1e-12);
      CHECK(exactly_symmetric(x.J, n));
      if (!nsk || D == &Dsym) CHECK(exactly_symmetric(x.K, n));
      const JKResult j = run(s, *D, true, false, o), k = run(s, *D, false, true, o);
      CHECK(j.K.empty());
      CHECK(k.J.empty());
      CHECK(rel_err(j.J, build_jk(orb, *D, true, false, o).J) <= 1e-12);
      CHECK(rel_err(k.K, build_jk(orb, *D, false, true, o).K) <= 1e-12);
    }
}

Basis rebuilt(const Basis& b, std::vector<Shell> shells) { return Basis(std::move(shells), b.angular(), b.normalization()); }

std::filesystem::path temp_file(const char* stem) {
  return std::filesystem::temp_directory_path() / (std::string(stem) + "_" + std::to_string(std::random_device{}()) + ".gjk");
}

}  // namespace

TEST_CASE("StoredJK: agreement with build_jk (water, ammonia; def2-SVP, cc-pVTZ; omega 0, +-0.4)") {
  for (const auto& at : {water(), ammonia()}) {
    const Basis svp = load_basis(at, "def2-svp");
    for (double omega : {0.0, 0.4, -0.4}) check_against_build_jk(svp, omega, 7);
    check_against_build_jk(load_basis(at, "cc-pvtz"), 0.0, 17);
  }
}

TEST_CASE("StoredJK: random general contractions up to l = 4, spherical and cartesian") {
  std::mt19937_64 rng(99);
  for (Angular ang : {Angular::Spherical, Angular::Cartesian}) {
    const Basis orb = random_basis(rng, {{0, 3, 2}, {1, 2, 2}, {2, 2, 1}, {3, 1, 2}, {4, 2, 1}, {1, 1, 1}}, ang, 1.5);
    INFO((ang == Angular::Spherical ? "spherical" : "cartesian"));
    for (double omega : {0.0, 0.4, -0.4}) check_against_build_jk(orb, omega, 23);
    // unscreened against the dense tensor
    ExecOptions off;
    off.screening = Screening::off();
    const StoredJK s = make(orb, off);
    const Vec D = random_density(orb, 5);
    Vec Jr, Kr;
    reference_jk(orb, 1, D.data(), Jr, Kr);
    const JKResult x = run(s, D, true, true, off);
    CHECK(rel_err(x.J, Jr) <= 1e-11);
    CHECK(rel_err(x.K, Kr) <= 1e-11);
  }
}

TEST_CASE("StoredJK: separated fragments drop pairs; results within the screening bound") {
  const Basis orb = load_basis(water_dimer_far(), "def2-svp");
  ExecOptions off;
  off.screening = Screening::off();
  for (double tau : {1e-14, 1e-10}) {
    ExecOptions o;
    o.screening.threshold = tau;
    const std::size_t screened = StoredJK::bytes_needed(orb, o), full = StoredJK::bytes_needed(orb, off);
    INFO("tau " << tau << " bytes " << screened << " of " << full);
    CHECK(screened < full);
    if (tau == 1e-10) CHECK(screened < full / 2);
    const StoredJK s = make(orb, o);
    CHECK(s.bytes() == screened);
    const Vec D = cat(random_density(orb, 31), random_density(orb, 32));
    const JKResult ref = build_jk(orb, D, true, true, off);
    const JKResult x = run(s, D, true, true, o), y = run(s, D, true, true, off);
    for (const JKResult* r : {&x, &y}) {
      CHECK(max_diff(r->J, ref.J) <= bound(orb, tau, D));
      CHECK(max_diff(r->K, ref.K) <= bound(orb, tau, D));
    }
    // build_jk (J + K) forms K only from quartets whose K bound passes tau (the others take its J-engine path, J
    // only); StoredJK adds K for every computed quartet: the K matrices agree within the screening bound. The rest
    // agrees to rounding with a store of doubles (mixed precision: within the bound, tests below)
    ExecOptions fo = o;
    fo.stored_precision = StoredPrecision::Full;
    const StoredJK sf = make(orb, fo);
    const JKResult bj = build_jk(orb, D, true, true, o), bk = build_jk(orb, D, false, true, o);
    CHECK(rel_err(run(sf, D, true, true, o).J, bj.J) <= 1e-12);
    CHECK(max_diff(x.K, bj.K) <= bound(orb, tau, D));
    CHECK(rel_err(run(sf, D, false, true, o).K, bk.K) <= 1e-12);
  }
}

TEST_CASE("StoredJK: difference densities") {
  const auto at = water();
  const Basis orb = load_basis(at, "def2-svp");
  const std::size_t n2 = orb.nbf() * orb.nbf();
  const StoredJK s = make(orb, opts());
  const Vec D0 = core_density(orb, at);
  Vec dD = random_density(orb, 41);
  for (double& x : dD) x *= 1e-9;
  Vec D1(n2);
  for (std::size_t i = 0; i < n2; ++i) D1[i] = D0[i] + dD[i];
  ExecOptions off;
  off.screening = Screening::off();
  for (double tau : {1e-14, 1e-11}) {
    ExecOptions o;
    o.screening.threshold = tau;
    INFO("tau " << tau);
    const JKResult a = run(s, D0, true, true, o), b = run(s, dD, true, true, o);
    const JKResult ref = build_jk(orb, D1, true, true, off);
    Vec J(n2), K(n2);
    for (std::size_t i = 0; i < n2; ++i) {
      J[i] = a.J[i] + b.J[i];
      K[i] = a.K[i] + b.K[i];
    }
    // skipping error of both calls plus rounding of the (large) D0 part
    const double tolJ = 2.0 * bound(orb, tau, D1) + 1e-13 * max_abs(ref.J);
    const double tolK = 2.0 * bound(orb, tau, D1) + 1e-13 * max_abs(ref.K);
    CHECK(max_diff(J, ref.J) <= tolJ);
    CHECK(max_diff(K, ref.K) <= tolK);
    // the skipped part of the difference build alone is within the bound
    const JKResult bx = run(s, dD, true, true, off);
    CHECK(max_diff(b.J, bx.J) <= bound(orb, tau, dD));
    CHECK(max_diff(b.K, bx.K) <= bound(orb, tau, dD));
    CHECK(max_diff(run(s, dD, true, false, o).J, bx.J) <= bound(orb, tau, dD));
    CHECK(max_diff(run(s, dD, false, true, o).K, bx.K) <= bound(orb, tau, dD));
    if (tau == 1e-11) CHECK(max_diff(b.J, bx.J) > 0.0);  // something really was skipped
  }
  const Vec Z(n2, 0.0);
  for (const ExecOptions& o : {opts(), off}) {
    const JKResult z = run(s, Z, true, true, o);
    CHECK(max_abs(z.J) == 0.0);
    CHECK(max_abs(z.K) == 0.0);
  }
}

TEST_CASE("StoredJK: bit-identical for 1 and 4 threads (build and contraction)") {
  const Basis orb = load_basis(ammonia(), "def2-svp");
  ExecOptions o1 = opts(0.4, true), o4 = o1;
  o1.nthreads = 1;
  o4.nthreads = 4;
  const StoredJK s1 = make(orb, o1), s4 = make(orb, o4);
  const Vec D = cat(random_density(orb, 51, false), random_density(orb, 52));
  const JKResult a = run(s1, D, true, true, o1), b = run(s1, D, true, true, o4), c = run(s4, D, true, true, o4);
  CHECK(bit_equal(a.J, b.J));
  CHECK(bit_equal(a.K, b.K));
  CHECK(bit_equal(a.J, c.J));
  CHECK(bit_equal(a.K, c.K));
}

TEST_CASE("StoredJK: partly screened difference densities fold exactly the parts their chunks write") {
  // Two waters 10 A apart: a difference density on one of them (and much smaller or none on the other) leaves
  // whole bra rows and parts of others without a quartet, so the chunks write (and the fold adds) only a part of
  // their buffers, which are reused by later chunks and calls. Bit-identical for every thread count and window
  // (buffer_bytes 8: one chunk ahead of the fold), equal to build_jk with the same screening, the same bits in
  // repeated calls on one object and through the streaming form (per-quartet path).
  const auto at = water_dimer_far();
  const Basis orb = load_basis(at, "def2-svp");
  const std::size_t n = orb.nbf(), n2 = n * n, h = n / 2;  // functions of the first water: 0 .. h-1
  const StoredJK s = make(orb, opts());
  const Vec D0 = core_density(orb, at);
  auto part = [&](double fa, double fb) {
    Vec d(n2, 0.0);
    for (std::size_t a = 0; a < n; ++a)
      for (std::size_t b = 0; b < n; ++b) d[a * n + b] = D0[a * n + b] * (a < h && b < h ? fa : a >= h && b >= h ? fb : 0.0);
    return d;
  };
  const Vec dA = part(1e-8, 0.0), dAB = part(1e-6, 1e-12), tiny = part(1e-30, 1e-30);
  const auto file = temp_file("sjk_part");
  std::string why;
  auto str = StoredJK::create_streaming(file, orb, opts(), StoredJK::min_stream_buffer_bytes(orb, opts()) * 4, &why);
  REQUIRE_MESSAGE(str.has_value(), why);
  for (const Vec* dD : {&dA, &dAB, &tiny})
    for (int nd : {1, 2})
      for (bool nsk : {false, true}) {
        Vec D = *dD;
        if (nd == 2) D = cat(*dD, part(0.0, 1e-9));
        if (nsk) D[1] += 1e-10;  // non-symmetric
        ExecOptions o1 = opts(0.0, nsk), o4 = o1, o3 = o1;
        o1.screening.threshold = o4.screening.threshold = o3.screening.threshold = 1e-11;
        o1.nthreads = 1;
        o4.nthreads = 4;
        o3.nthreads = 3;
        o3.buffer_bytes = 8;
        for (int what = 0; what < 3; ++what) {
          const bool wj = what != 1, wk = what != 0;
          INFO("density " << (dD == &dA ? "A" : dD == &dAB ? "AB" : "tiny") << " nd " << nd << " nsk " << nsk << " J " << wj
                          << " K " << wk);
          const JKResult a = run(s, D, wj, wk, o1), b = run(s, D, wj, wk, o4), c = run(s, D, wj, wk, o3);
          run(s, D0, true, true, o4);  // a full call in between: buffers written everywhere
          const JKResult d = run(s, D, wj, wk, o4), e = run(*str, D, wj, wk, o4);
          for (const JKResult* x : {&b, &c, &d, &e}) {
            CHECK(bit_equal(a.J, x->J));
            CHECK(bit_equal(a.K, x->K));
          }
          const JKResult ref = build_jk(orb, D, wj, wk, o4);
          if (dD == &tiny && nd == 1 && !nsk) {  // every quartet skipped
            CHECK(max_abs(a.J) == 0.0);
            CHECK(max_abs(a.K) == 0.0);
          } else {
            if (wj) CHECK(rel_err(a.J, ref.J) <= 1e-12);
            // J + K: build_jk forms K only from quartets whose K bound passes tau (see above), StoredJK from all
            if (wk && !wj) CHECK(rel_err(a.K, ref.K) <= 1e-12);
            if (wk && wj) CHECK(max_diff(a.K, ref.K) <= bound(orb, 1e-11, D));
          }
        }
      }
  str.reset();
  std::filesystem::remove(file);
}

TEST_CASE("StoredJK: bytes_needed and the memory budget") {
  const Basis orb = load_basis(water(), "def2-svp");
  for (const ExecOptions& o : {opts(), opts(-0.4)}) {
    const std::size_t need = StoredJK::bytes_needed(orb, o);
    std::string why;
    auto s = StoredJK::create(orb, o, need, &why);
    REQUIRE(s.has_value());
    CHECK(s->bytes() == need);
    CHECK(!StoredJK::create(orb, o, need - 1, &why).has_value());
    CHECK(why.find("budget") != std::string::npos);
  }
}

TEST_CASE("StoredJK: save / load round trip and rejection of foreign files") {
  const auto at = water();
  const Basis orb = load_basis(at, "def2-svp");
  const ExecOptions o = opts(0.4);
  const StoredJK s = make(orb, o);
  const auto path = temp_file("bite_stored_jk");
  s.save(path);
  auto tmp = path;
  tmp += ".tmp";
  CHECK(!std::filesystem::exists(tmp));
  const Vec D = random_density(orb, 61, false);
  std::string why;
  {
    auto l = StoredJK::load(path, orb, o, kBig, &why);
    REQUIRE_MESSAGE(l.has_value(), why);
    CHECK(l->bytes() == s.bytes());
    const JKResult a = run(s, D, true, true, opts(0.4, true)), b = run(*l, D, true, true, opts(0.4, true));
    CHECK(bit_equal(a.J, b.J));
    CHECK(bit_equal(a.K, b.K));
    CHECK(!StoredJK::load(path, orb, o, s.bytes() - 1, &why).has_value());
  }
  auto rejected = [&](const Basis& b, const ExecOptions& op, const std::filesystem::path& p, const char* what) {
    why.clear();
    INFO(std::string(what));
    CHECK(!StoredJK::load(p, b, op, kBig, &why).has_value());
    CHECK(!why.empty());
    MESSAGE((std::string(what) + ": " + why));
  };
  std::vector<Shell> sh(orb.input_shells().begin(), orb.input_shells().end());
  {
    auto g = sh;
    for (Shell& x : g)
      if (x.atom == 1) x.center[0] += 1e-6;
    rejected(rebuilt(orb, g), o, path, "changed geometry");
  }
  {
    auto e = sh;
    e[2].exponents[0] *= 1.0 + 1e-12;
    rejected(rebuilt(orb, e), o, path, "changed exponent");
  }
  rejected(load_basis(at, "def2-svp", Angular::Cartesian), o, path, "changed angular type");
  rejected(orb, opts(0.41), path, "changed omega");
  {
    ExecOptions t = o;
    t.screening.threshold = 1e-12;
    rejected(orb, t, path, "changed threshold");
  }
  rejected(orb, o, path.string() + ".missing", "missing file");
  // damaged copies
  std::vector<char> bytes(std::filesystem::file_size(path));
  {
    std::ifstream f(path, std::ios::binary);
    f.read(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  }
  const auto bad = temp_file("bite_stored_jk_bad");
  auto write = [&](const std::vector<char>& v) {
    std::ofstream f(bad, std::ios::binary | std::ios::trunc);
    f.write(v.data(), static_cast<std::streamsize>(v.size()));
  };
  {
    auto t = bytes;
    t.resize(t.size() - 1000);
    write(t);
    rejected(orb, o, bad, "truncated payload");
  }
  {
    auto t = bytes;
    t[t.size() / 2] ^= 0x10;
    write(t);
    rejected(orb, o, bad, "flipped payload byte");
  }
  {
    auto t = bytes;
    t.push_back(0);
    write(t);
    rejected(orb, o, bad, "extended file");
  }
  std::filesystem::remove(bad);
  std::filesystem::remove(path);
}

TEST_CASE("StoredJK: symmetric input with nonsymmetric_k takes the default path; J agrees with build_jk") {
  const Basis orb = load_basis(ammonia(), "def2-svp");
  const StoredJK s = make(orb, opts());
  const Vec Dsym = cat(random_density(orb, 61), random_density(orb, 62));
  const JKResult a = run(s, Dsym, true, true, opts(0.0, false)), b = run(s, Dsym, true, true, opts(0.0, true));
  CHECK(bit_equal(a.J, b.J));
  CHECK(bit_equal(a.K, b.K));
  const JKResult ref = build_jk(orb, Dsym, true, true, opts());
  CHECK(rel_err(a.J, ref.J) <= 1e-12);
  CHECK(rel_err(a.K, ref.K) <= 1e-12);
}

TEST_CASE("direct and stored JK handle mixed symmetric and nonsymmetric densities") {
  const Basis orb({{0, {0.0, 0.1, 0.0}, {0.7}, {1.0}},
                   {1, {1.5, 0.0, 0.3}, {1.3}, {1.0}}}, Angular::Spherical);
  const Vec D = cat(cat(random_density(orb, 71), random_density(orb, 72, false)),
                    cat(random_density(orb, 73), random_density(orb, 74, false)));
  const std::size_t n2 = orb.nbf() * orb.nbf();
  ExecOptions one = opts(0.0, true);
  one.screening = Screening::off();
  one.nthreads = 1;
  ExecOptions many = one;
  many.nthreads = 4;
  const StoredJK stored = make(orb, one);
  const JKResult direct = build_jk(orb, D, true, true, one);
  const JKResult direct_many = build_jk(orb, D, true, true, many);
  const JKResult cached = run(stored, D, true, true, one);
  const JKResult cached_many = run(stored, D, true, true, many);
  CHECK(bit_equal(direct.J, direct_many.J));
  CHECK(bit_equal(direct.K, direct_many.K));
  CHECK(bit_equal(cached.J, cached_many.J));
  CHECK(bit_equal(cached.K, cached_many.K));
  CHECK(rel_err(direct.J, cached.J) <= 1e-12);
  CHECK(rel_err(direct.K, cached.K) <= 1e-12);
  for (std::size_t d = 0; d < 4; ++d) {
    const Vec single(D.begin() + static_cast<std::ptrdiff_t>(d * n2),
                     D.begin() + static_cast<std::ptrdiff_t>((d + 1) * n2));
    const JKResult x = build_jk(orb, single, true, true, one);
    const JKResult y = run(stored, single, true, true, one);
    const auto offset = static_cast<std::ptrdiff_t>(d * n2);
    CHECK(std::equal(x.J.begin(), x.J.end(), direct.J.begin() + offset));
    CHECK(std::equal(x.K.begin(), x.K.end(), direct.K.begin() + offset));
    CHECK(std::equal(y.J.begin(), y.J.end(), cached.J.begin() + offset));
    CHECK(std::equal(y.K.begin(), y.K.end(), cached.K.begin() + offset));
  }
}

TEST_CASE("StoredJK streaming: bit-identical to the in-memory form, values in memory bounded by the buffer") {
  const Basis orb = load_basis(ammonia(), "def2-svp");
  const ExecOptions o = opts(0.4);
  const StoredJK mem = make(orb, o);
  const auto path = temp_file("bite_stored_jk_stream");
  mem.save(path);
  const std::size_t fsize = std::filesystem::file_size(path);
  const std::size_t blk = StoredJK::min_stream_buffer_bytes(orb, o);
  REQUIRE(blk > 0);
  std::string why;
  CHECK(!StoredJK::open_streaming(path, orb, o, blk - 1, &why).has_value());  // smaller than one block
  CHECK(why.find(std::to_string(blk)) != std::string::npos);
  CHECK(!StoredJK::create_streaming(path.string() + ".c", orb, o, blk - 1, &why).has_value());

  const Vec D = cat(random_density(orb, 81, false), random_density(orb, 82));
  Vec dD = random_density(orb, 83);
  for (double& x : dD) x *= 1e-9;
  ExecOptions o1 = opts(0.4), o4 = opts(0.4, true), tight = opts(0.4);
  o1.nthreads = 1;
  o4.nthreads = 4;
  tight.screening.threshold = 1e-11;  // skips most quartets of dD: windows start inside chunks
  struct Call {
    const Vec* D;
    bool j, k;
    ExecOptions op;
  };
  const std::vector<Call> calls = {{&D, true, true, o1}, {&D, true, true, o4}, {&D, true, false, o4},
                                   {&D, false, true, o1}, {&dD, true, true, tight}};
  // one block exactly, a few blocks (less than the largest bra row), more than the whole file
  for (std::size_t buffer : {blk, 3 * blk, 2 * fsize}) {
    INFO("buffer " << buffer << ", block " << blk << ", file " << fsize);
    auto s = StoredJK::open_streaming(path, orb, o, buffer, &why);
    REQUIRE_MESSAGE(s.has_value(), why);
    CHECK(s->streaming());
    CHECK(s->bytes() < mem.bytes());
    for (const Call& c : calls) {
      const JKResult a = run(mem, *c.D, c.j, c.k, c.op), b = run(*s, *c.D, c.j, c.k, c.op);
      CHECK(bit_equal(a.J, b.J));
      CHECK(bit_equal(a.K, b.K));
      CHECK(s->peak_buffer_bytes() > 0);
      CHECK(s->peak_buffer_bytes() <= buffer);
    }
    CHECK(mem.peak_buffer_bytes() == 0);
  }

  // create_streaming writes save()'s file byte for byte, through a one-block window
  const auto cpath = temp_file("bite_stored_jk_create");
  {
    ExecOptions c4 = o;
    c4.nthreads = 4;
    auto c = StoredJK::create_streaming(cpath, orb, c4, blk, &why);
    REQUIRE_MESSAGE(c.has_value(), why);
    const JKResult a = run(mem, D, true, true, o4), b = run(*c, D, true, true, o4);
    CHECK(bit_equal(a.J, b.J));
    CHECK(bit_equal(a.K, b.K));
    CHECK(c->peak_buffer_bytes() <= blk);
  }
  auto slurp = [](const std::filesystem::path& p) {
    std::vector<char> v(std::filesystem::file_size(p));
    std::ifstream f(p, std::ios::binary);
    f.read(v.data(), static_cast<std::streamsize>(v.size()));
    return v;
  };
  CHECK(slurp(cpath) == slurp(path));
  std::filesystem::remove(cpath);
  std::filesystem::remove(path);
}

// The row kernels (one symmetric density, values in memory) against the per-run kernels of the streaming form
// (the scalar order of the same arithmetic) with a non-finite density: +inf, -inf or NaN at one symmetric pair of
// positions, all positions in turn, so also at the tail of the 5 / 9 / 15 / 25-value ket blocks of the J dot product
// (an unused vector lane must not turn 0 * inf into NaN). NaNs compare as NaN (payloads may differ), the rest bit
// for bit.
TEST_CASE("StoredJK: row kernels bit-identical to the scalar order with inf / NaN in the density") {
  std::mt19937_64 rng(7);
  const Basis orb = random_basis(rng, {{2, 1, 1}, {1, 2, 1}, {0, 2, 1}, {2, 2, 1}}, Angular::Spherical, 1.0);
  const std::size_t n = orb.nbf();
  // threshold 1e-9: double and float blocks
  for (const double tau : {1e-14, 1e-9}) {
  ExecOptions o;
  o.nthreads = 1;
  o.screening.threshold = tau;
  const StoredJK mem = make(orb, o);
  const auto path = temp_file("bite_stored_jk_nonfinite");
  mem.save(path);
  std::string why;
  auto st = StoredJK::open_streaming(path, orb, o, 2 * std::filesystem::file_size(path), &why);
  REQUIRE_MESSAGE(st.has_value(), why);
  auto same = [](const Vec& a, const Vec& b) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i)
      if (!(std::isnan(a[i]) && std::isnan(b[i])) && std::memcmp(&a[i], &b[i], sizeof(double)) != 0) return false;
    return true;
  };
  const Vec D0 = random_density(orb, 5);
  int bad = 0, nonfinite = 0;
  for (const double z : {std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity(),
                         std::numeric_limits<double>::quiet_NaN()})
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t j = i; j < n; ++j) {
        Vec D = D0;
        D[i * n + j] = D[j * n + i] = z;
        for (const int nt : {1, 4}) {
          ExecOptions c = o;
          c.nthreads = nt;
          const JKResult a = run(mem, D, true, true, c), b = run(*st, D, true, true, c);
          if (!same(a.J, b.J) || !same(a.K, b.K)) ++bad;
          for (double x : a.J) nonfinite += std::isfinite(x) ? 0 : 1;
        }
      }
  CHECK(nonfinite > 0);
  CHECK(bad == 0);
  std::filesystem::remove(path);
  }
}

// ---- StoredPrecision::Mixed (W53 M5): blocks with Q_P Q_Q <= 2^24 tau_b as float ------------------------------------

namespace {
ExecOptions prec(StoredPrecision p, double tau, double omega = 0.0) {
  ExecOptions o = opts(omega);
  o.screening.threshold = tau;
  o.stored_precision = p;
  return o;
}
/// largest |a - b|, inf if any difference is not finite (max_diff ignores a NaN)
double max_diff_strict(const Vec& a, const Vec& b) {
  double d = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double x = std::fabs(a[i] - b[i]);
    if (!std::isfinite(x)) return std::numeric_limits<double>::infinity();
    d = std::max(d, x);
  }
  return d;
}
std::vector<char> slurp_file(const std::filesystem::path& p) {
  std::vector<char> v(std::filesystem::file_size(p));
  std::ifstream f(p, std::ios::binary);
  f.read(v.data(), static_cast<std::streamsize>(v.size()));
  return v;
}
/// The checksum of the file format (stored_jk.cpp mix(), over the whole file in the pieces of the header fields)
std::uint64_t mix_piece(std::uint64_t h, const char* c, std::size_t n) {
  std::size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    std::uint64_t w;
    std::memcpy(&w, c + i, 8);
    h = (h ^ w) * 0x100000001b3ULL;
    h ^= h >> 29;
  }
  for (; i < n; ++i) h = (h ^ static_cast<unsigned char>(c[i])) * 0x100000001b3ULL;
  return h;
}
constexpr StoredPrecision kFull = StoredPrecision::Full, kMixed = StoredPrecision::Mixed;
}  // namespace

TEST_CASE("StoredJK mixed precision: every integral within the storage threshold") {
  // J of the density (E_cd + E_dc) / 2 is the column (..|cd): Mixed against Full, contraction unscreened, is the
  // rounding error of the single integrals
  double worst = 0.0;
  for (const double omega : {0.0, 0.4, -0.4})
    for (const double tau : {1e-12, 1e-10, 1e-8, 1e-6}) {
      const Basis orb = load_basis(water(), "def2-svp");
      const std::size_t n = orb.nbf(), n2 = n * n;
      const StoredJK f = make(orb, prec(kFull, tau, omega)), m = make(orb, prec(kMixed, tau, omega));
      CHECK(m.bytes() <= f.bytes());  // up to 1e-10 this compact molecule has too few float blocks to pay for their index
      if (tau >= 1e-8) CHECK(m.bytes() < f.bytes());
      ExecOptions off;
      off.screening = Screening::off();
      double w = 0.0;
      for (std::size_t c = 0; c < n; ++c)
        for (std::size_t d = 0; d <= c; ++d) {
          Vec D(n2, 0.0);
          D[c * n + d] += 0.5;
          D[d * n + c] += 0.5;
          w = std::max(w, max_diff_strict(run(m, D, true, false, off).J, run(f, D, true, false, off).J));
        }
      INFO("omega " << omega << " tau " << tau << " largest error / tau " << w / tau);
      if (tau >= 1e-8) CHECK(w > 0.0);
      CHECK(w <= tau * (1.0 + 1e-9) + 1e-15);
      worst = std::max(worst, w / tau);
    }
  MESSAGE("largest error of one integral / threshold: " << worst);
}

TEST_CASE("StoredJK mixed precision: J and K within the documented bound") {
  // |J_mixed - J_full| <= tau sum |D| (every term of the sum rounded by at most tau), which is below the documented
  // nbf^2 tau max(1, max|D|); against the exact integrals the documented bound holds for Mixed as for Full
  std::mt19937_64 rng(5);
  double worst_sharp = 0.0, worst_doc = 0.0;
  ExecOptions off;
  off.screening = Screening::off();
  for (const Basis& orb : {load_basis(water_dimer_far(), "def2-svp"), load_basis(ammonia(), "cc-pvtz"),
                           random_basis(rng, {{0, 3, 2}, {1, 2, 2}, {2, 2, 1}, {3, 1, 2}, {1, 1, 1}}, Angular::Cartesian, 1.5)}) {
    const std::size_t n2 = orb.nbf() * orb.nbf();
    const Vec Ds = random_density(orb, 3), Dn = random_density(orb, 4, false), D2 = cat(Ds, Dn);
    const JKResult exact = build_jk(orb, Ds, true, true, off);
    for (const double tau : {1e-14, 1e-12, 1e-10, 1e-8, 1e-6}) {
      const StoredJK f = make(orb, prec(kFull, tau)), m = make(orb, prec(kMixed, tau));
      INFO("nbf " << orb.nbf() << " tau " << tau);
      double sum = 0.0;
      for (double x : Ds) sum += std::fabs(x);
      for (const bool screened : {false, true}) {
        const ExecOptions o = screened ? prec(kMixed, tau) : off;
        const JKResult a = run(f, Ds, true, true, o), b = run(m, Ds, true, true, o);
        const double e = std::max(max_diff_strict(a.J, b.J), max_diff_strict(a.K, b.K));
        const double round = 1e-14 * std::max(max_abs(a.J), max_abs(a.K));
        CHECK(e <= tau * sum + round);
        worst_sharp = std::max(worst_sharp, (e - round) / (tau * sum));
        const double x = std::max(max_diff_strict(b.J, exact.J), max_diff_strict(b.K, exact.K));
        CHECK(x <= bound(orb, tau, Ds) + round);
        worst_doc = std::max(worst_doc, (x - round) / bound(orb, tau, Ds));
        // one row kernel per part of a row against the per-run kernels (two densities): J is the same sum
        ExecOptions ns = o;
        ns.nonsymmetric_k = true;
        const JKResult c = run(f, D2, true, true, ns), d = run(m, D2, true, true, ns);
        double sum2 = 0.0;
        for (std::size_t i = 0; i < n2; ++i) sum2 = std::max(sum2, std::max(std::fabs(D2[i]), std::fabs(D2[n2 + i])));
        CHECK(max_diff_strict(c.J, d.J) <= tau * sum2 * static_cast<double>(n2) + round);
        CHECK(max_diff_strict(c.K, d.K) <= tau * sum2 * static_cast<double>(n2) + round);
      }
    }
  }
  MESSAGE("largest J / K error over tau sum|D|: " << worst_sharp << "; against exact over the documented bound: " << worst_doc);
}

TEST_CASE("StoredJK mixed precision: bits independent of threads, storage form and buffer; sizes as reported") {
  std::mt19937_64 rng(11);
  // odd block sizes, blocks above 625 values (not compiled shapes), general contractions
  const Basis rnd = random_basis(rng, {{0, 3, 2}, {1, 2, 2}, {2, 2, 1}, {3, 1, 2}, {0, 1, 1}, {1, 1, 1}}, Angular::Spherical, 2.0);
  const Basis dimer = load_basis(water_dimer_far(), "def2-svp");
  for (const Basis* orb : {&dimer, &rnd})
    for (const double tau : {1e-13, 1e-10, 1e-7}) {
      INFO("nbf " << orb->nbf() << " tau " << tau);
      ExecOptions o1 = prec(kMixed, tau), o4 = o1;
      o1.nthreads = 1;
      o4.nthreads = 4;
      const StoredJK a = make(*orb, o1), b = make(*orb, o4);
      CHECK(a.bytes() == StoredJK::bytes_needed(*orb, o1));
      std::string why;
      CHECK(StoredJK::create(*orb, o1, a.bytes(), &why).has_value());
      CHECK(!StoredJK::create(*orb, o1, a.bytes() - 1, &why).has_value());
      const auto pa = temp_file("sjk_mixed_a"), pb = temp_file("sjk_mixed_b"), pc = temp_file("sjk_mixed_c"),
                 pf = temp_file("sjk_mixed_f");
      a.save(pa);
      b.save(pb);
      const auto bytes = slurp_file(pa);
      CHECK(bytes == slurp_file(pb));
      make(*orb, prec(kFull, tau)).save(pf);
      const std::size_t full = std::filesystem::file_size(pf);
      CHECK(bytes.size() < full);
      const Vec D1 = random_density(*orb, 9), D2 = cat(D1, random_density(*orb, 10, false));
      Vec dD = D1;
      for (double& x : dD) x *= 1e-3;
      const std::size_t blk = StoredJK::min_stream_buffer_bytes(*orb, o1);
      CHECK(!StoredJK::open_streaming(pa, *orb, o1, blk - 1, &why).has_value());
      for (const std::size_t buffer : {blk, blk + 12, 3 * blk, 2 * bytes.size()}) {
        INFO("buffer " << buffer);
        {
          auto c = StoredJK::create_streaming(pc, *orb, o4, buffer, &why);
          REQUIRE_MESSAGE(c.has_value(), why);
          CHECK(slurp_file(pc) == bytes);
          c->save(pb);  // a streaming object copies its file
          CHECK(slurp_file(pb) == bytes);
        }
        auto l = StoredJK::load(pa, *orb, o1, a.bytes(), &why);
        REQUIRE_MESSAGE(l.has_value(), why);
        auto s = StoredJK::open_streaming(pa, *orb, o1, buffer, &why);
        REQUIRE_MESSAGE(s.has_value(), why);
        for (const Vec* D : {&D1, &D2, static_cast<const Vec*>(&dD)})
          for (const bool nsk : {false, true}) {
            ExecOptions c1 = o1, c4 = o4;
            c1.nonsymmetric_k = c4.nonsymmetric_k = nsk;
            const JKResult r = run(a, *D, true, true, c1);
            for (const JKResult& x : {run(a, *D, true, true, c4), run(b, *D, true, true, c4), run(*l, *D, true, true, c4),
                                      run(*s, *D, true, true, c1), run(*s, *D, true, true, c4)}) {
              CHECK(bit_equal(r.J, x.J));
              CHECK(bit_equal(r.K, x.K));
            }
            CHECK(s->peak_buffer_bytes() <= buffer);
          }
      }
      for (const auto& p : {pa, pb, pc, pf}) std::filesystem::remove(p);
    }
}

TEST_CASE("StoredJK mixed precision: no float blocks without screening or below 2^-120, same bits as full") {
  const Basis orb = load_basis(water(), "def2-svp");
  const Vec D = random_density(orb, 21);
  ExecOptions off = opts();
  off.screening = Screening::off();
  for (ExecOptions o : {off, prec(kMixed, 1e-40)}) {
    ExecOptions f = o;
    f.stored_precision = kFull;
    const JKResult a = run(make(orb, o), D, true, true, off), b = run(make(orb, f), D, true, true, off);
    CHECK(bit_equal(a.J, b.J));
    CHECK(bit_equal(a.K, b.K));
  }
  CHECK(StoredJK::bytes_needed(orb, off) == [&] { ExecOptions f = off; f.stored_precision = kFull; return StoredJK::bytes_needed(orb, f); }());
}

TEST_CASE("StoredJK file versions: precision mismatch and foreign versions rejected, version 1 read as full") {
  const Basis orb = load_basis(water(), "def2-svp");
  const ExecOptions full = prec(kFull, 1e-10), mixed = prec(kMixed, 1e-10);
  const StoredJK f = make(orb, full), m = make(orb, mixed);
  const auto pf = temp_file("sjk_v2_full"), pm = temp_file("sjk_v2_mixed"), p1 = temp_file("sjk_v1");
  f.save(pf);
  m.save(pm);
  std::string why;
  auto rejects = [&](const std::filesystem::path& p, const ExecOptions& o, const char* text) {
    for (const bool stream : {false, true}) {
      why.clear();
      CHECK(!(stream ? StoredJK::open_streaming(p, orb, o, kBig, &why) : StoredJK::load(p, orb, o, kBig, &why)).has_value());
      CHECK_MESSAGE(why.find(text) != std::string::npos, why);
    }
  };
  rejects(pf, mixed, "stored precision differs");
  rejects(pm, full, "stored precision differs");
  // a version-1 file: the version-2 file of the full store without its precision field
  std::vector<char> v = slurp_file(pf);
  std::uint64_t nfp = 0;
  std::memcpy(&nfp, v.data() + 24, 8);
  const std::size_t field = 8 + 4 + 4 + 8 + 8 + static_cast<std::size_t>(nfp) + 8 + 8;  // up to and with the threshold
  v.erase(v.begin() + static_cast<std::ptrdiff_t>(field), v.begin() + static_cast<std::ptrdiff_t>(field + 4));
  const std::uint32_t one = 1;
  std::memcpy(v.data() + 8, &one, 4);
  std::uint64_t h = 0xcbf29ce484222325ULL;
  std::size_t at = 0;
  for (const std::size_t len : {std::size_t{8}, std::size_t{4}, std::size_t{4}, std::size_t{8}, std::size_t{8},
                                static_cast<std::size_t>(nfp), std::size_t{8}, std::size_t{8}, v.size() - 8 - field}) {
    h = mix_piece(h, v.data() + at, len);
    at += len;
  }
  REQUIRE(at == v.size() - 8);
  std::memcpy(v.data() + at, &h, 8);
  auto write = [&](const std::vector<char>& x) {
    std::ofstream o(p1, std::ios::binary | std::ios::trunc);
    o.write(x.data(), static_cast<std::streamsize>(x.size()));
  };
  write(v);
  const Vec D = random_density(orb, 33);
  const JKResult want = run(f, D, true, true, full);
  {
    auto l = StoredJK::load(p1, orb, full, kBig, &why);
    REQUIRE_MESSAGE(l.has_value(), why);
    auto s = StoredJK::open_streaming(p1, orb, full, kBig, &why);
    REQUIRE_MESSAGE(s.has_value(), why);
    for (const JKResult& x : {run(*l, D, true, true, full), run(*s, D, true, true, full)}) {
      CHECK(bit_equal(want.J, x.J));
      CHECK(bit_equal(want.K, x.K));
    }
  }
  rejects(p1, mixed, "version 1");
  const std::uint32_t three = 3;
  std::memcpy(v.data() + 8, &three, 4);
  write(v);
  rejects(p1, full, "format version differs");
  rejects(p1, mixed, "format version differs");
  for (const auto& p : {pf, pm, p1}) std::filesystem::remove(p);
}

// ---- the file of create_streaming: time limit and failed writes (W53 Q52) -------------------------------------------

namespace {
// A slow or full disk (drv::sjk::set_write_hook), one per writing thread: bytes from g_slow_from on take 1 / g_rate
// seconds each, bytes from g_full_at on do not fit, one write takes at most g_most bytes, and behind the first MiB the
// writer waits for *g_wait.
thread_local double g_rate = 0.0;
thread_local std::uint64_t g_slow_from = 0, g_full_at = UINT64_MAX;
thread_local std::size_t g_most = SIZE_MAX;
thread_local const std::atomic<bool>* g_wait = nullptr;
std::size_t slow_disk(std::uint64_t offset, std::size_t len) {
  if (g_wait && offset > (1u << 20))
    while (!g_wait->load()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
  len = std::min(len, g_most);
  if (g_rate > 0.0 && offset + len > g_slow_from)
    std::this_thread::sleep_for(std::chrono::duration<double>(static_cast<double>(len) / g_rate));
  if (offset + len <= g_full_at) return len;
  return offset >= g_full_at ? 0 : static_cast<std::size_t>(g_full_at - offset);
}
struct SlowDisk {
  SlowDisk(double rate, std::uint64_t slow_from, std::uint64_t full_at) {
    g_rate = rate;
    g_slow_from = slow_from;
    g_full_at = full_at;
    drv::sjk::set_write_hook(slow_disk);
  }
  ~SlowDisk() {
    drv::sjk::set_write_hook(nullptr);
    g_rate = 0.0;
    g_slow_from = 0;
    g_full_at = UINT64_MAX;
  }
};
/// An empty directory of its own, removed at the end
struct TempDir {
  std::filesystem::path dir;
  explicit TempDir(const char* name) : dir(temp_file(name)) {
    std::filesystem::remove_all(dir);
    std::filesystem::create_directory(dir);
  }
  ~TempDir() {
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
  }
  std::size_t entries() const {
    return static_cast<std::size_t>(
        std::distance(std::filesystem::directory_iterator(dir), std::filesystem::directory_iterator()));
  }
};
}  // namespace

TEST_CASE("StoredJK::create_streaming: a write limit ends a slow write cleanly") {
  const Basis orb = load_basis(water(), "cc-pvtz");  // 13 MB
  ExecOptions o = opts();
  o.nthreads = 4;
  const TempDir t("bite_stored_jk_limit");
  const auto path = t.dir / "x.jk", ref = t.dir / "ref.jk";
  const StoredJK mem = make(orb, o);
  mem.save(ref);
  const std::uint64_t fsize = std::filesystem::file_size(ref);
  { std::ofstream(path) << "a file that was there"; }
  const std::size_t blk = StoredJK::min_stream_buffer_bytes(orb, o);
  std::string why;

  // slow from the start (one window or many), and only from the middle on
  struct Case {
    std::size_t buffer;
    double rate;
    std::uint64_t slow_from;
    double limit;  // of the last case: long enough for the real disk to take the first half
  };
  for (const Case& c : {Case{std::size_t{1} << 26, 5e6, 0, 0.5}, Case{8 * blk, 5e6, 0, 0.5}, Case{8 * blk, 1e5, fsize / 2, 5.0}}) {
    INFO("buffer " << c.buffer << " slow from " << c.slow_from);
    const SlowDisk disk(c.rate, c.slow_from, UINT64_MAX);
    StreamWrite w;
    w.max_seconds = c.limit;
    why.clear();
    CHECK_FALSE(StoredJK::create_streaming(path, orb, o, c.buffer, w, &why).has_value());
    CHECK(w.limit_exceeded);
    CHECK(w.max_seconds == c.limit);
    CHECK(w.seconds >= 0.05);  // not before a tenth of the limit
    CHECK(w.bytes_total == fsize);
    CHECK(w.bytes_written > c.slow_from);
    CHECK(w.bytes_written < fsize);
    CHECK(why.find("MB/s") != std::string::npos);
    CHECK(t.entries() == 2);  // no temporary file
    CHECK(slurp_file(path).size() == 21);
  }

  // a limit that is not reached: the same file and the same J and K; the counters start again
  for (const std::size_t buffer : {8 * blk, std::size_t{1} << 26}) {
    StreamWrite w;
    w.max_seconds = 1e5;
    w.limit_exceeded = true;
    w.bytes_written = 7;
    const auto s = StoredJK::create_streaming(path, orb, o, buffer, w, &why);
    REQUIRE_MESSAGE(s.has_value(), why);
    CHECK_FALSE(w.limit_exceeded);
    CHECK(w.bytes_written == fsize);
    CHECK(w.bytes_total == fsize);
    CHECK(slurp_file(path) == slurp_file(ref));
    const Vec D = random_density(orb, 91);
    const JKResult a = run(mem, D, true, true, o), b = run(*s, D, true, true, o);
    CHECK(bit_equal(a.J, b.J));
    CHECK(bit_equal(a.K, b.K));
  }
  CHECK(t.entries() == 2);

  // 0 and infinity: no limit, however slow
  for (const double none : {0.0, std::numeric_limits<double>::infinity()}) {
    const SlowDisk disk(1e8, 0, UINT64_MAX);
    StreamWrite w;
    w.max_seconds = none;
    CHECK(StoredJK::create_streaming(path, orb, o, 8 * blk, w, &why).has_value());
    CHECK(w.seconds > 0.1);
  }
  // not the limit: a buffer below one block
  StreamWrite w;
  w.max_seconds = 1.0;
  CHECK_FALSE(StoredJK::create_streaming(path, orb, o, blk - 1, w, &why).has_value());
  CHECK_FALSE(w.limit_exceeded);
  for (const double bad : {-1.0, std::numeric_limits<double>::quiet_NaN()}) {
    w.max_seconds = bad;
    CHECK_THROWS_AS((void)StoredJK::create_streaming(path, orb, o, blk, w, &why), std::invalid_argument);
  }
}

TEST_CASE("StoredJK: failed writes throw at once and leave no file behind") {
  const Basis orb = load_basis(ammonia(), "def2-svp");
  ExecOptions o = opts();
  o.nthreads = 4;
  const StoredJK mem = make(orb, o);
  const std::size_t buffer = 4 * StoredJK::min_stream_buffer_bytes(orb, o);
  const TempDir t("bite_stored_jk_fail");
  const auto path = t.dir / "x.jk";
  for (const double limit : {0.0, 1e5}) {
    INFO("limit " << limit);
    StreamWrite w;
    w.max_seconds = limit;
    // full in the header, in the middle of a piece, and at the checksum
    const std::uint64_t fsize = [&] {
      (void)StoredJK::create_streaming(path, orb, o, buffer, w);
      std::filesystem::remove(path);
      return w.bytes_total;
    }();
    for (const std::uint64_t at : {std::uint64_t{3}, fsize / 2 + 1, fsize - 4}) {
      INFO("full at " << at << " of " << fsize);
      const SlowDisk disk(0.0, 0, at);
      CHECK_THROWS_AS((void)StoredJK::create_streaming(path, orb, o, buffer, w), std::runtime_error);
      CHECK(w.bytes_written == at);
      CHECK_FALSE(w.limit_exceeded);
      CHECK(t.entries() == 0);
      CHECK_THROWS_AS(mem.save(path), std::runtime_error);
      CHECK(t.entries() == 0);
    }
    // an exception in one of the threads that compute a window: first window, a later one
    for (const long task : {0L, 40L}) {
      drv::sjk::set_streaming_fault(task);
      CHECK_THROWS_AS((void)StoredJK::create_streaming(path, orb, o, buffer, w), std::runtime_error);
      CHECK(t.entries() == 0);
    }
    // the final name cannot be taken: a directory that is not empty
    std::filesystem::create_directories(path / "sub");
    CHECK_THROWS_AS((void)StoredJK::create_streaming(path, orb, o, buffer, w), std::runtime_error);
    CHECK(t.entries() == 1);
    std::filesystem::remove_all(path);
    // no such directory
    CHECK_THROWS_AS((void)StoredJK::create_streaming(t.dir / "no" / "x.jk", orb, o, buffer, w), std::runtime_error);
#if defined(__linux__)
    // no permission to create files (root may always)
    if (geteuid() != 0) {
      std::filesystem::permissions(t.dir, std::filesystem::perms::owner_read | std::filesystem::perms::owner_exec);
      CHECK_THROWS_AS((void)StoredJK::create_streaming(path, orb, o, buffer, w), std::runtime_error);
      std::filesystem::permissions(t.dir, std::filesystem::perms::owner_all);
      CHECK(t.entries() == 0);
    }
    // a real short write, then a real error: the largest file size allowed is reached in the middle
    std::string what;
    {
      rlimit old{};
      REQUIRE(getrlimit(RLIMIT_FSIZE, &old) == 0);
      const auto handler = std::signal(SIGXFSZ, SIG_IGN);
      rlimit small = old;
      small.rlim_cur = 100003;
      setrlimit(RLIMIT_FSIZE, &small);
      try {
        (void)StoredJK::create_streaming(path, orb, o, buffer, w);
      } catch (const std::runtime_error& e) {
        what = e.what();
      }
      setrlimit(RLIMIT_FSIZE, &old);
      std::signal(SIGXFSZ, handler);
    }
    CHECK(what.find("File too large") != std::string::npos);
    CHECK(w.bytes_written == 100003);
    CHECK(t.entries() == 0);
#endif
    // a file that somebody else calls <path>.tmp is left alone
    auto foreign = path;
    foreign += ".tmp";
    { std::ofstream(foreign) << "mine"; }
    {
      const SlowDisk disk(0.0, 0, 1000);
      CHECK_THROWS_AS((void)StoredJK::create_streaming(path, orb, o, buffer, w), std::runtime_error);
    }
    CHECK(slurp_file(foreign).size() == 4);
    std::filesystem::remove(foreign);
    CHECK(t.entries() == 0);
    // and afterwards everything works
    CHECK(StoredJK::create_streaming(path, orb, o, buffer, w).has_value());
    std::filesystem::remove(path);
  }
}

TEST_CASE("StoredJK::create_streaming: short writes are continued, one late first write is not a slow disk") {
  const Basis orb = load_basis(water(), "cc-pvtz");
  const TempDir t("bite_stored_jk_short");
  const auto path = t.dir / "x.jk", ref = t.dir / "ref.jk";
  make(orb, opts()).save(ref);
  const std::size_t buffer = std::size_t{1} << 26;
  g_most = 300007;
  for (const double limit : {0.0, 1e5}) {
    const SlowDisk disk(0.0, 0, UINT64_MAX);
    StreamWrite w;
    w.max_seconds = limit;
    CHECK(StoredJK::create_streaming(path, orb, opts(), buffer, w).has_value());
    CHECK(w.bytes_written == w.bytes_total);
    CHECK(slurp_file(path) == slurp_file(ref));
  }
  g_most = SIZE_MAX;
  // the first bytes (the 8 of the magic) take 2 s of a limit of 15 s, more than a tenth of it
  static std::atomic<bool> first;
  first = true;
  drv::sjk::set_write_hook([](std::uint64_t, std::size_t len) {
    if (first.exchange(false)) std::this_thread::sleep_for(std::chrono::seconds(2));
    return len;
  });
  StreamWrite w;
  w.max_seconds = 15.0;
  std::string why;
  const bool ok = StoredJK::create_streaming(path, orb, opts(), buffer, w, &why).has_value();
  drv::sjk::set_write_hook(nullptr);
  CHECK_MESSAGE(ok, why);
  CHECK(w.seconds >= 2.0);
}

TEST_CASE("StoredJK::create_streaming: two objects write one path at once") {
  const Basis orb = load_basis(water(), "cc-pvtz");
  const TempDir t("bite_stored_jk_two");
  const auto path = t.dir / "x.jk", ref = t.dir / "ref.jk";
  ExecOptions o = opts();
  o.nthreads = 2;
  const StoredJK mem = make(orb, o);
  mem.save(ref);
  const Vec D = random_density(orb, 92);
  const JKResult want = run(mem, D, true, true, o);
  auto good = [&](const std::optional<StoredJK>& s) {
    if (!s) return false;
    const JKResult x = run(*s, D, true, true, o);
    return bit_equal(x.J, want.J) && bit_equal(x.K, want.K);
  };
  // B gives up after A has finished; B gives up while A writes; both finish, one after the other
  for (const int order : {0, 1, 2}) {
    INFO("order " << order);
    std::filesystem::remove(path);
    std::atomic<bool> a_done{false}, b_done{false};
    std::optional<StoredJK> a, b;
    StreamWrite wa, wb;
    std::string ea, eb;
    drv::sjk::set_write_hook(slow_disk);
    std::thread tb([&] {
      if (order != 1) g_wait = &a_done;
      if (order != 2) {
        g_rate = 2e6;
        wb.max_seconds = 0.3;
      }
      try {
        b = StoredJK::create_streaming(path, orb, o, std::size_t{1} << 26, wb);
      } catch (const std::exception& e) {
        eb = e.what();
      }
      b_done = true;
    });
    std::thread ta([&] {
      if (order == 1) g_wait = &b_done;
      try {
        a = StoredJK::create_streaming(path, orb, o, std::size_t{1} << 26, wa);
      } catch (const std::exception& e) {
        ea = e.what();
      }
      a_done = true;
    });
    ta.join();
    tb.join();
    drv::sjk::set_write_hook(nullptr);
    CHECK(ea == "");
    CHECK(eb == "");
    CHECK(good(a));
    CHECK(b.has_value() == (order == 2));
    CHECK(wb.limit_exceeded == (order != 2));
    if (order == 2) CHECK(good(b));
    CHECK(slurp_file(path) == slurp_file(ref));
    CHECK(t.entries() == 2);
  }
}

#if defined(__linux__)
// Run by the next test case in processes of its own
TEST_CASE("StoredJK two processes child" * doctest::skip()) {
  const char* path = std::getenv("BITE_TEST_JK_PATH");
  const char* give_up = std::getenv("BITE_TEST_JK_GIVE_UP");
  if (!path || !give_up) return;
  const bool slow = std::atoi(give_up) != 0;
  const SlowDisk disk(slow ? 2e6 : 2e7, 0, UINT64_MAX);
  StreamWrite w;
  if (slow) w.max_seconds = 0.3;
  const auto s = StoredJK::create_streaming(path, load_basis(water(), "cc-pvtz"), opts(), std::size_t{1} << 26, w);
  CHECK(s.has_value() == !slow);
  CHECK(w.limit_exceeded == slow);
}

TEST_CASE("StoredJK::create_streaming: two processes write one path at once") {
  const Basis orb = load_basis(water(), "cc-pvtz");
  const TempDir t("bite_stored_jk_proc");
  const auto path = t.dir / "x.jk", ref = t.dir / "ref.jk";
  make(orb, opts()).save(ref);
  const std::string exe = std::filesystem::read_symlink("/proc/self/exe").string();
  // both finish; one gives up while the other writes (0.65 s)
  for (const int give_up : {0, 1}) {
    INFO("one gives up: " << give_up);
    std::filesystem::remove(path);
    int rc[2] = {-1, -1};
    auto child = [&](int k) {
      const std::string cmd = "BITE_TEST_JK_PATH='" + path.string() + "' BITE_TEST_JK_GIVE_UP=" +
                              std::to_string(k == 1 ? give_up : 0) + " OMP_NUM_THREADS=2 '" + exe +
                              "' -ns -tc='StoredJK two processes child' > /dev/null";
      rc[k] = std::system(cmd.c_str());
    };
    std::thread t0(child, 0), t1(child, 1);
    t0.join();
    t1.join();
    CHECK(rc[0] == 0);
    CHECK(rc[1] == 0);
    CHECK(slurp_file(path) == slurp_file(ref));
    CHECK(t.entries() == 2);
  }
}

namespace {
std::atomic<int> g_signals{0};
void count_signal(int) { ++g_signals; }
}  // namespace

TEST_CASE("StoredJK: a write interrupted by signals is continued") {
  // A writer thread on a full pipe that nobody empties: once the kernel reports the thread asleep, it is blocked in
  // write(). A signal is sent only then (handler without SA_RESTART), so each one interrupts a blocked write, however
  // busy the machine is. No step depends on a sleep or on the order in which the threads run.
  struct sigaction act {}, old {};
  act.sa_handler = count_signal;  // sa_flags = 0: no SA_RESTART
  sigemptyset(&act.sa_mask);
  REQUIRE(sigaction(SIGUSR1, &act, &old) == 0);
  std::vector<char> data(1u << 20), fill(1u << 16, 'x');
  for (std::size_t i = 0; i < data.size(); ++i) data[i] = static_cast<char>(i * 2654435761u >> 24);

  // plain: the bare system call, to show that the signals do end it; else write_some
  for (const bool plain : {true, false}) {
    INFO("plain write: " << plain);
    int fd[2];
    REQUIRE(pipe(fd) == 0);
    const int flags = fcntl(fd[1], F_GETFL);
    REQUIRE(fcntl(fd[1], F_SETFL, flags | O_NONBLOCK) == 0);
    std::size_t filled = 0;
    for (const std::size_t len : {fill.size(), std::size_t{1}})
      for (;;) {
        const auto n = ::write(fd[1], fill.data(), len);
        if (n <= 0) break;
        filled += static_cast<std::size_t>(n);
      }
    REQUIRE(fcntl(fd[1], F_SETFL, flags) == 0);

    std::atomic<long> tid{0};
    std::atomic<bool> finished{false};
    int eintr = 0, short_counts = 0, failed = 0;
    std::thread writer([&] {
      tid = static_cast<long>(syscall(SYS_gettid));
      for (std::size_t done = 0; done < data.size() && failed == 0;) {
        const std::size_t len = data.size() - done;
        const std::ptrdiff_t n =
            plain ? ::write(fd[1], data.data() + done, len) : drv::sjk::write_some(fd[1], data.data() + done, len);
        if (n > 0) {
          done += static_cast<std::size_t>(n);
          if (static_cast<std::size_t>(n) < len) ++short_counts;
        } else if (n < 0 && errno == EINTR) {
          ++eintr;
        } else {
          ++failed;
        }
      }
      finished = true;
    });
    while (tid == 0) std::this_thread::yield();
    const std::string stat = "/proc/self/task/" + std::to_string(tid.load()) + "/stat";
    auto asleep = [&] {
      std::ifstream f(stat);
      std::string line;
      std::getline(f, line);
      const auto at = line.rfind(") ");
      return at != std::string::npos && line[at + 2] == 'S';
    };
    int sent = 0;
    auto interrupt = [&] {
      while (!asleep() && !finished) std::this_thread::yield();
      if (finished) return;
      const int before = g_signals;
      pthread_kill(writer.native_handle(), SIGUSR1);
      while (g_signals == before) std::this_thread::yield();
      ++sent;
    };
    std::vector<char> got, part(fill.size());
    auto take = [&] {
      const auto n = read(fd[0], part.data(), part.size());
      if (n > 0) got.insert(got.end(), part.begin(), part.begin() + n);
      return n > 0;
    };
    // nothing written yet: every signal is an EINTR. Then room for a part: the first signal ends the call with a short
    // count, the others find a call that has written nothing
    for (int k = 0; k < 5; ++k) interrupt();
    for (int round = 0; round < 4; ++round) {
      CHECK(take());
      for (int k = 0; k < 3; ++k) interrupt();
    }
    while (got.size() < filled + data.size() && take()) {
    }
    writer.join();
    close(fd[1]);
    close(fd[0]);
    CHECK(sent == 5 + 4 * 3);
    if (plain) CHECK(eintr >= 5);
    else CHECK(eintr == 0);
    CHECK(short_counts >= 1);
    CHECK(failed == 0);
    REQUIRE(got.size() == filled + data.size());
    CHECK(std::equal(data.begin(), data.end(), got.begin() + static_cast<std::ptrdiff_t>(filled)));
  }
  sigaction(SIGUSR1, &old, nullptr);
}
#endif
