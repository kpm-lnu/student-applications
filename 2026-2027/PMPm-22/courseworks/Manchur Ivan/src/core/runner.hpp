#pragma once
// Один запуск: задача × екземпляр × алгоритм × бюджет × сід.
//
// Протокол:
//  * завантаження екземпляра НЕ входить у бюджет часу;
//  * побудова початкового розв'язку ВХОДИТЬ у бюджет (таймер стартує перед init);
//  * початковий розв'язок будується з окремого потоку RNG (stream 0), а пошук
//    використовує stream 1 — тому при однаковому сіді початковий розв'язок
//    однаковий для всіх алгоритмів;
//  * після пошуку перевіряється допустимість і збіг інкрементної вартості з
//    повним перерахунком.
#include <cmath>
#include <ostream>
#include <stdexcept>
#include <string>

#include "algorithms/registry.hpp"
#include "core/curve.hpp"
#include "core/params.hpp"
#include "core/problem.hpp"
#include "core/report.hpp"
#include "core/rng.hpp"
#include "core/timer.hpp"

namespace ls {

struct RunConfig {
    std::string problem, instance, algo, params;
    double time = 1.0;
    uint64_t seed = 0;
};

template <class P>
RunReport run_once(const RunConfig& cfg, std::ostream* solution_out = nullptr) {
    P p(cfg.instance);
    Params params(cfg.params);
    Rng rng_init(cfg.seed, 0), rng_search(cfg.seed, 1);
    Curve curve;

    TimeBudget budget(cfg.time);
    p.init(rng_init);

    RunReport r;
    r.init_cost = p.cost();
    curve.record(budget.now(), r.init_cost);

    Context ctx{rng_search, budget, curve, params};
    r.stats = run_algorithm(cfg.algo, p, ctx);
    r.elapsed = budget.now();

    auto unused = params.unused();
    if (!unused.empty()) {
        std::string s;
        for (auto& k : unused) s += (s.empty() ? "" : ", ") + k;
        throw std::invalid_argument("unused parameters for '" + cfg.algo + "': " + s);
    }

    const double full = p.full_cost();
    const double tol = 1e-6 * std::max(1.0, std::abs(full));
    if (std::abs(p.cost() - full) > tol)
        throw std::logic_error("incremental cost " + std::to_string(p.cost()) +
                               " != full recomputation " + std::to_string(full));

    r.problem = cfg.problem;
    r.instance = cfg.instance;
    r.algo = cfg.algo;
    r.params = params.to_string();
    r.time_budget = cfg.time;
    r.seed = cfg.seed;
    r.final_cost = full;
    r.objective = p.objective();
    r.valid = p.valid();
    r.curve = curve.points();
    if (solution_out) p.write_solution(*solution_out);
    return r;
}

}  // namespace ls
