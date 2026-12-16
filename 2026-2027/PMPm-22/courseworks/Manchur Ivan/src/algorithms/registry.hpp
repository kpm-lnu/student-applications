#pragma once
// Реєстр алгоритмів: ім'я з CLI -> шаблонна функція над типом задачі.
// Новий алгоритм: додати заголовок і рядок у run_algorithm та algorithm_names.
#include <stdexcept>
#include <string>
#include <vector>

#include "algorithms/algorithms.hpp"
#include "algorithms/descent.hpp"
#include "core/problem.hpp"

namespace ls {

inline std::vector<std::string> algorithm_names() {
    return {"descent", "hc", "sa_lin", "sa_exp", "ta", "lahc", "gd"};
}

template <class P>
AlgoStats run_algorithm(const std::string& name, P& p, Context& ctx) {
    if (name == "descent") return descent(p, ctx);
    if (name == "hc") return hill_climbing(p, ctx);
    if (name == "sa_lin") return sim_annealing(p, ctx, SaAcceptor::Cooling::Linear);
    if (name == "sa_exp") return sim_annealing(p, ctx, SaAcceptor::Cooling::Exponential);
    if (name == "ta") return threshold_accepting(p, ctx);
    if (name == "lahc") return late_acceptance(p, ctx);
    if (name == "gd") return great_deluge(p, ctx);
    throw std::invalid_argument("unknown algorithm: " + name);
}

}  // namespace ls
