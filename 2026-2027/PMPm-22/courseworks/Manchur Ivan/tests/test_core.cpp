// Тести ядра: RNG, параметри, крива збіжності, таймер.
#include <cmath>
#include <set>
#include <vector>

#include "core/curve.hpp"
#include "core/params.hpp"
#include "core/rng.hpp"
#include "core/timer.hpp"
#include "test_framework.hpp"

using namespace ls;

TEST(rng_same_seed_same_sequence) {
    Rng a(42), b(42);
    for (int i = 0; i < 1000; ++i) REQUIRE(a.next() == b.next());
}

TEST(rng_streams_and_seeds_differ) {
    Rng a(42, 0), b(42, 1), c(43, 0);
    int same_ab = 0, same_ac = 0;
    for (int i = 0; i < 100; ++i) {
        auto x = a.next();
        same_ab += x == b.next();
        same_ac += x == c.next();
    }
    REQUIRE(same_ab == 0);
    REQUIRE(same_ac == 0);
}

TEST(rng_below_range_and_uniformity) {
    Rng r(1);
    const int n = 10, draws = 200000;
    std::vector<int> cnt(n, 0);
    for (int i = 0; i < draws; ++i) {
        auto x = r.below(n);
        REQUIRE(x < static_cast<uint64_t>(n));
        ++cnt[x];
    }
    // хі-квадрат з 9 ступенями свободи; поріг 27.9 відповідає p ≈ 0.001
    double chi2 = 0, e = double(draws) / n;
    for (int c : cnt) chi2 += (c - e) * (c - e) / e;
    REQUIRE_MSG(chi2 < 27.9, "chi2=" + std::to_string(chi2));
}

TEST(rng_uniform_and_range) {
    Rng r(7);
    double sum = 0;
    for (int i = 0; i < 100000; ++i) {
        double u = r.uniform();
        REQUIRE(u >= 0 && u < 1);
        sum += u;
        auto k = r.range(-3, 3);
        REQUIRE(k >= -3 && k <= 3);
    }
    REQUIRE(std::abs(sum / 100000 - 0.5) < 0.01);
}

TEST(rng_shuffle_is_permutation_and_deterministic) {
    std::vector<int> a(100), b(100);
    for (int i = 0; i < 100; ++i) a[i] = b[i] = i;
    Rng r1(5), r2(5);
    r1.shuffle(a);
    r2.shuffle(b);
    REQUIRE(a == b);
    REQUIRE(std::set<int>(a.begin(), a.end()).size() == 100);
}

TEST(params_parse_and_unused) {
    Params p("T0=100, T_end=0.5,mode=fast");
    REQUIRE(p.get_double("T0", 0) == 100);
    REQUIRE(p.get_double("missing", 3.5) == 3.5);
    REQUIRE(p.get_string("mode", "") == "fast");
    auto u = p.unused();
    REQUIRE(u.size() == 1 && u[0] == "T_end");
    REQUIRE(p.to_string() == "T0=100,T_end=0.5,mode=fast");
}

TEST(params_errors) {
    bool threw = false;
    try { Params("a=1,a=2"); } catch (const std::invalid_argument&) { threw = true; }
    REQUIRE(threw);
    threw = false;
    try { Params("novalue"); } catch (const std::invalid_argument&) { threw = true; }
    REQUIRE(threw);
    threw = false;
    try { Params p("L=12x"); p.get_int("L", 0); } catch (const std::invalid_argument&) { threw = true; }
    REQUIRE(threw);
    REQUIRE(Params("").unused().empty());
}

TEST(curve_log_binning) {
    Curve c(1e-4, 10);
    // 10000 покращень рівномірно на [0, 1] с -> не більше ~ 4 декади * 10 + 1 точок
    for (int i = 1; i <= 10000; ++i) c.record(i * 1e-4, 10000 - i);
    REQUIRE(c.points().size() <= 42);
    REQUIRE(c.points().back().best == 0);
    for (size_t i = 1; i < c.points().size(); ++i) {
        REQUIRE(c.points()[i].t > c.points()[i - 1].t);
        REQUIRE(c.points()[i].best < c.points()[i - 1].best);
    }
}

TEST(time_budget_stops_near_limit) {
    TimeBudget b(0.05);
    uint64_t it = 0;
    double last_frac = 0;
    while (b.running()) {
        ++it;
        REQUIRE(b.frac() >= last_frac && b.frac() <= 1);
        last_frac = b.frac();
    }
    double t = b.now();
    REQUIRE(t >= 0.05);
    REQUIRE_MSG(t < 0.06, "elapsed=" + std::to_string(t));
    REQUIRE(b.frac() == 1.0);
    REQUIRE(it > 1000);
}
