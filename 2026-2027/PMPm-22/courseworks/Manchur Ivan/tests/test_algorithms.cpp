// Тести алгоритмів: на виході — найкращий знайдений розв'язок (= мінімум кривої
// збіжності), допустимий; кожен алгоритм не гірший за початковий розв'язок;
// обов'язкові параметри справді обов'язкові.
#include <algorithm>

#include "core/runner.hpp"
#include "problems/ahc041/ahc041.hpp"
#include "problems/toy/toy_perm.hpp"
#include "problems/tsp/tsp.hpp"
#include "test_framework.hpp"

using namespace ls;

namespace {
const std::string kData = LS_DATA_DIR;

struct AlgoCase {
    const char* algo;
    const char* params;
};
const AlgoCase kCases[] = {
    {"descent", ""},           {"hc", "patience=5000"}, {"sa_lin", "T0=2,T_end=0.01"},
    {"sa_exp", "T0=2,T_end=0.01"}, {"ta", "tau0=1"},       {"lahc", "L=500"},
    {"gd", "W=5"},
};

template <class P>
void check_run(const RunConfig& cfg) {
    auto r = run_once<P>(cfg);
    const std::string tag = cfg.problem + "/" + cfg.algo;
    REQUIRE_MSG(r.valid, tag);
    REQUIRE_MSG(r.final_cost <= r.init_cost, tag);
    double curve_min = r.init_cost;
    for (auto& pt : r.curve) curve_min = std::min(curve_min, pt.best);
    REQUIRE_MSG(std::abs(r.final_cost - curve_min) <= 1e-6 * std::max(1.0, std::abs(curve_min)),
                tag + ": final " + std::to_string(r.final_cost) + " != best " + std::to_string(curve_min));
    REQUIRE_MSG(r.stats.iterations > 0, tag);
}
}  // namespace

TEST(algorithms_return_best_solution_tsp) {
    for (auto& c : kCases) check_run<Tsp>({"tsp", kData + "/tsplib/eil51.tsp", c.algo, c.params, 0.1, 1});
}

TEST(algorithms_return_best_solution_toy) {
    for (auto& c : kCases) check_run<ToyPerm>({"toy", "300", c.algo, c.params, 0.05, 2});
}

TEST(algorithms_return_best_solution_ahc041) {
    // AHC: абсолютні одиниці; приблизні значення лише для перевірки механіки
    const AlgoCase cases[] = {{"hc", "patience=20000"}, {"sa_lin", "T0=200,T_end=1"}, {"sa_exp", "T0=200,T_end=1"},
                              {"ta", "tau0=100"},       {"lahc", "L=1000"},           {"gd", "W=500"}};
    for (auto& c : cases) check_run<Ahc041>({"ahc041", kData + "/ahc/ahc041/in/0000.txt", c.algo, c.params, 0.1, 3});
}

TEST(sa_random_walk_still_returns_best) {
    // Дуже висока температура: поточний розв'язок блукає, але повернутися має найкращий.
    check_run<Tsp>({"tsp", kData + "/tsplib/kroA100.tsp", "sa_lin", "T0=1e9,T_end=1e8", 0.05, 4});
    check_run<Tsp>({"tsp", kData + "/tsplib/kroA100.tsp", "gd", "W=1e9", 0.05, 4});
}

TEST(hc_restarts_happen) {
    auto r = run_once<Tsp>({"tsp", kData + "/tsplib/eil51.tsp", "hc", "patience=1000", 0.1, 5});
    REQUIRE(r.stats.restarts > 10);
    REQUIRE(r.valid);
}

TEST(missing_required_params_are_errors) {
    for (const char* algo : {"hc", "sa_lin", "sa_exp", "ta", "lahc", "gd"}) {
        bool threw = false;
        try { run_once<ToyPerm>({"toy", "50", algo, "", 0.01, 1}); } catch (const std::invalid_argument&) { threw = true; }
        REQUIRE_MSG(threw, algo);
    }
    bool threw = false;
    try { run_once<ToyPerm>({"toy", "50", "sa_exp", "T0=1,T_end=5", 0.01, 1}); } catch (const std::invalid_argument&) { threw = true; }
    REQUIRE_MSG(threw, "T_end > T0 must be rejected");
}

TEST(tsp_scale_is_mean_nearest_neighbor_distance) {
    Tsp p(kData + "/tsplib/eil51.tsp");
    double s = 0;
    for (int i = 0; i < p.n(); ++i) s += p.dist(i, p.neighbors(i)[0]);
    REQUIRE(std::abs(p.scale() - s / p.n()) < 1e-9);
}
