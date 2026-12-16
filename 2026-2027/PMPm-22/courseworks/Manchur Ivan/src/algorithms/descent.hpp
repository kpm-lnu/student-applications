#pragma once
// Випадковий спуск: приймає хід, якщо delta <= 0. Без перезапусків і без
// параметрів. Найпростіший алгоритм, що відповідає контракту з core/problem.hpp;
// служить smoke-тестом каркаса і нижньою базовою лінією для порівняння.
#include "core/problem.hpp"

namespace ls {

template <class P>
AlgoStats descent(P& p, Context& ctx) {
    AlgoStats st;
    while (ctx.budget.running()) {
        auto m = p.random_move(ctx.rng);
        double d = p.delta(m);
        ++st.iterations;
        if (d <= 0) {
            p.apply(m);
            ++st.accepted;
            if (d < 0) ctx.improved(p.cost());
        }
    }
    return st;
}

}  // namespace ls
