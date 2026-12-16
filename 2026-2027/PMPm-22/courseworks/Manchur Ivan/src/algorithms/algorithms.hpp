#pragma once
// Алгоритми локального пошуку (опис — README.md). Сигнатура: AlgoStats algo(P&, Context&).
//
//   hc      — Hill Climbing з випадковими перезапусками; параметр patience — кількість
//             ітерацій без строгого покращення поточного розв'язку до перезапуску.
//   sa_lin  — SA, лінійне охолодження T0 -> T_end.
//   sa_exp  — SA, геометричне охолодження T0 -> T_end.
//   ta      — Threshold Accepting, поріг tau0 -> 0 лінійно.
//   lahc    — Late Acceptance HC, довжина історії L.
//   gd      — Great Deluge, ширина W (рівень спадає до рекорду).
// T0, T_end, tau0, W — у одиницях problem_scale(p).
#include "algorithms/acceptors.hpp"
#include "algorithms/common.hpp"
#include "core/problem.hpp"

namespace ls {

template <class P>
AlgoStats hill_climbing(P& p, Context& ctx) {
    const long long patience = ctx.params.require_int("patience");
    if (patience < 1) throw std::invalid_argument("hc: need patience >= 1");
    AlgoStats st;
    BestTracker<P> best(p, ctx);
    long long stale = 0;
    double cur_best = p.cost();  // найкраще значення в поточному «підйомі»
    while (ctx.budget.running()) {
        if (stale >= patience) {
            best.before_unknown_change();
            p.init(ctx.rng);  // перезапуск з нового початкового розв'язку
            ++st.restarts;
            stale = 0;
            cur_best = p.cost();
            best.after_change();
            continue;
        }
        const auto m = p.random_move(ctx.rng);
        const double d = p.delta(m);
        ++st.iterations;
        ++stale;
        if (d <= 0) {
            p.apply(m);
            ++st.accepted;
            if (d < 0) {
                best.after_change();
                if (p.cost() < cur_best) {
                    cur_best = p.cost();
                    stale = 0;
                }
            }
        }
    }
    best.finish();
    return st;
}

template <class P>
AlgoStats sim_annealing(P& p, Context& ctx, SaAcceptor::Cooling cooling) {
    const double s = problem_scale(p);
    SaAcceptor acc(cooling, ctx.params.require_double("T0") * s, ctx.params.require_double("T_end") * s);
    return acceptance_search(p, ctx, acc);
}

template <class P>
AlgoStats threshold_accepting(P& p, Context& ctx) {
    TaAcceptor acc(ctx.params.require_double("tau0") * problem_scale(p));
    return acceptance_search(p, ctx, acc);
}

template <class P>
AlgoStats late_acceptance(P& p, Context& ctx) {
    LahcAcceptor acc(ctx.params.require_int("L"), p.cost());
    return acceptance_search(p, ctx, acc);
}

template <class P>
AlgoStats great_deluge(P& p, Context& ctx) {
    GdAcceptor acc(ctx.params.require_double("W") * problem_scale(p), p.cost());
    return acceptance_search(p, ctx, acc);
}

}  // namespace ls
