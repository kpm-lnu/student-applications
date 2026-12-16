#pragma once
// Узагальнені перевірки для будь-якої задачі (див. core/problem.hpp).
// Кожна нова задача має пройти check_delta і check_snapshot.
#include <cmath>
#include <string>

#include "core/rng.hpp"
#include "test_framework.hpp"

namespace ls::test {

inline bool close(double a, double b) { return std::abs(a - b) <= 1e-6 * std::max(1.0, std::abs(b)); }

// Після кожного з n_moves випадкових ходів: delta == різниця повних перерахунків,
// cost() == full_cost(), розв'язок допустимий. Наприкінці: сума дельт ==
// різниця повних перерахунків між першим і останнім станом.
template <class P>
void check_delta(P& p, Rng& rng, int n_moves) {
    const double start = p.full_cost();
    double sum = 0;
    for (int k = 0; k < n_moves; ++k) {
        auto m = p.random_move(rng);
        const double before = p.full_cost();
        const double d = p.delta(m);
        p.apply(m);
        const double after = p.full_cost();
        REQUIRE_MSG(close(after - before, d), "move " + std::to_string(k) + ": delta=" + std::to_string(d) +
                                                  " actual=" + std::to_string(after - before));
        REQUIRE(close(p.cost(), after));
        sum += d;
    }
    REQUIRE(p.valid());
    REQUIRE(close(p.full_cost() - start, sum));
}

template <class P>
void check_snapshot(P& p, Rng& rng, int n_moves) {
    const double c0 = p.cost();
    auto s = p.snapshot();
    for (int k = 0; k < n_moves; ++k) p.apply(p.random_move(rng));
    p.restore(s);
    REQUIRE(close(p.cost(), c0));
    REQUIRE(close(p.full_cost(), c0));
    REQUIRE(p.valid());
}

}  // namespace ls::test
