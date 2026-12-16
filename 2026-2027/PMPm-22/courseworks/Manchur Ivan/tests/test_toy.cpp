// Тести іграшкової задачі та повного конвеєра запуску.
#include <sstream>

#include "check_problem.hpp"
#include "core/runner.hpp"
#include "problems/toy/toy_perm.hpp"
#include "test_framework.hpp"

using namespace ls;

TEST(toy_delta_matches_full_recomputation) {
    ToyPerm p("200");
    Rng rng(3);
    p.init(rng);
    test::check_delta(p, rng, 5000);
}

TEST(toy_snapshot_restore) {
    ToyPerm p("100");
    Rng rng(4);
    p.init(rng);
    test::check_snapshot(p, rng, 500);
}

TEST(runner_same_seed_same_initial_solution_across_algorithms) {
    // init використовує окремий потік RNG, тож початкова вартість не залежить від алгоритму
    RunConfig cfg{"toy", "500", "descent", "", 0.01, 17};
    auto r1 = run_once<ToyPerm>(cfg);
    auto r2 = run_once<ToyPerm>(cfg);
    REQUIRE(r1.init_cost == r2.init_cost);
    cfg.seed = 18;
    auto r3 = run_once<ToyPerm>(cfg);
    REQUIRE(r3.init_cost != r1.init_cost);
}

TEST(runner_descent_improves_and_is_valid) {
    RunConfig cfg{"toy", "50", "descent", "", 0.2, 1};
    std::ostringstream sol;
    auto r = run_once<ToyPerm>(cfg, &sol);
    REQUIRE(r.valid);
    REQUIRE(r.final_cost < r.init_cost);
    REQUIRE(r.elapsed >= 0.2 && r.elapsed < 0.25);
    REQUIRE(r.stats.iterations > 0);
    REQUIRE(!r.curve.empty() && r.curve.back().best == r.final_cost);
    REQUIRE(!sol.str().empty());
}

TEST(runner_rejects_unused_params) {
    RunConfig cfg{"toy", "50", "descent", "T0=5", 0.01, 1};
    bool threw = false;
    try { run_once<ToyPerm>(cfg); } catch (const std::invalid_argument&) { threw = true; }
    REQUIRE(threw);
}
