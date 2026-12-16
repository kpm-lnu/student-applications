#pragma once
// Правила прийняття ходу для acceptance_search (див. common.hpp).
// Параметри температури / порогу / рівня задаються в одиницях problem_scale(p)
// (для задач AHC — абсолютні одиниці cost, для TSP — середня відстань до
// найближчого сусіда). Розклади залежать від частки використаного часу frac = t/T.
#include <cmath>
#include <deque>
#include <stdexcept>
#include <vector>

#include "core/rng.hpp"

namespace ls {

// Імітація відпалу (Kirkpatrick, Gelatt, Vecchi, 1983): погіршення d приймається
// з імовірністю exp(-d / T).
struct SaAcceptor {
    enum class Cooling { Linear, Exponential };
    Cooling cooling;
    double t0, t_end;  // уже помножені на масштаб
    double inv_t = 0;

    SaAcceptor(Cooling c, double T0, double T_end) : cooling(c), t0(T0), t_end(T_end) {
        if (!(T0 > 0) || !(T_end > 0) || T_end > T0) throw std::invalid_argument("sa: need 0 < T_end <= T0");
    }
    void schedule(double f) {
        const double t = cooling == Cooling::Linear ? t0 + (t_end - t0) * f   // лінійне
                                                    : t0 * std::pow(t_end / t0, f);  // геометричне
        inv_t = 1.0 / t;
    }
    bool accept(double d, double, Rng& rng) { return rng.uniform() < std::exp(-d * inv_t); }
    void after(double) {}
};

// Прийняття за порогом (Dueck, Scheuer, 1990): погіршення d приймається, якщо
// d <= τ; поріг спадає лінійно від tau0 до 0.
struct TaAcceptor {
    double tau0, tau = 0;
    explicit TaAcceptor(double tau0_) : tau0(tau0_) {
        if (!(tau0_ > 0)) throw std::invalid_argument("ta: need tau0 > 0");
    }
    void schedule(double f) { tau = tau0 * (1.0 - f); }
    bool accept(double d, double, Rng&) { return d <= tau; }
    void after(double) {}
};

// Late Acceptance Hill Climbing (Burke, Bykov, 2017): кандидат приймається, якщо
// він не гірший за поточний або за вартість L ітерацій тому. Розклад від часу не залежить.
struct LahcAcceptor {
    std::vector<double> hist;
    size_t v = 0;
    LahcAcceptor(long long L, double initial_cost) {
        if (L < 1) throw std::invalid_argument("lahc: need L >= 1");
        hist.assign(static_cast<size_t>(L), initial_cost);
    }
    void schedule(double) {}
    bool accept(double d, double cur, Rng&) { return cur + d <= hist[v]; }
    void after(double cur) {
        hist[v] = cur;
        if (++v == hist.size()) v = 0;
    }
};

// Великий потоп (Dueck, 1993): кандидат приймається, якщо його вартість не
// перевищує рівня води B, який лише опускається. Варіант із часовим розкладом:
// B = min(B, best + W · (1 - t/T)) — рівень спадає до рекорду в кінці бюджету.
struct GdAcceptor {
    double w, level, best, f = 0;
    GdAcceptor(double W, double initial_cost) : w(W), level(initial_cost + W), best(initial_cost) {
        if (!(W > 0)) throw std::invalid_argument("gd: need W > 0");
    }
    void schedule(double frac) { f = frac; }
    bool accept(double d, double cur, Rng&) { return cur + d <= level; }
    void after(double cur) {
        if (cur < best) best = cur;
        const double target = best + w * (1.0 - f);
        if (target < level) level = target;
    }
};

}  // namespace ls
