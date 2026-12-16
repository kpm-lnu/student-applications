// Тести TSP: парсер і відстані (через оптимальні тури TSPLIB), дельта-оцінка,
// семантика ходів (які ребра зникають і з'являються), повний запуск.
#include <algorithm>
#include <fstream>
#include <map>
#include <set>
#include <sstream>

#include "check_problem.hpp"
#include "core/runner.hpp"
#include "problems/tsp/tsp.hpp"
#include "test_framework.hpp"

using namespace ls;

namespace {

const std::string kData = LS_DATA_DIR "/tsplib/";

struct Entry {
    std::string name, role;
    long long opt;
};

std::vector<Entry> instance_list() {
    std::ifstream f(kData + "instances.txt");
    std::vector<Entry> r;
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ss(line);
        Entry e;
        if (ss >> e.name >> e.opt >> e.role) r.push_back(e);
    }
    return r;
}

bool file_exists(const std::string& p) { return std::ifstream(p).good(); }

using Edge = std::pair<int, int>;
Edge edge(int a, int b) { return {std::min(a, b), std::max(a, b)}; }

std::multiset<Edge> edges(const std::vector<int>& t) {
    std::multiset<Edge> s;
    for (size_t i = 0; i < t.size(); ++i) s.insert(edge(t[i], t[(i + 1) % t.size()]));
    return s;
}

// Випадкові точки на гратці 0..99 (багато однакових відстаней — перевіряємо крайні випадки).
tsp::Instance synthetic(int n, uint64_t seed) {
    Rng r(seed);
    std::ostringstream s;
    s << "NAME : syn\nTYPE : TSP\nDIMENSION : " << n << "\nEDGE_WEIGHT_TYPE : EUC_2D\nNODE_COORD_SECTION\n";
    for (int i = 1; i <= n; ++i) s << i << " " << r.below(100) << " " << r.below(100) << "\n";
    s << "EOF\n";
    std::istringstream in(s.str());
    return tsp::parse_tsplib(in);
}

}  // namespace

TEST(tsp_instance_list_is_consistent) {
    auto list = instance_list();
    REQUIRE(list.size() >= 20);
    int test = 0, tune = 0;
    for (auto& e : list) {
        test += e.role == "test";
        tune += e.role == "tune";
        Tsp p(kData + e.name + ".tsp");  // усі файли завантажуються
        REQUIRE(p.n() > 10);
    }
    REQUIRE(test >= 10 && tune >= 3);
}

TEST(tsp_optimal_tours_have_published_length) {
    // Перевіряє парсер і всі формули відстаней (EUC_2D, ATT, GEO).
    int checked = 0;
    for (auto& e : instance_list()) {
        const std::string tour = kData + e.name + ".opt.tour";
        if (!file_exists(tour)) continue;
        Tsp p(kData + e.name + ".tsp");
        p.set_tour(tsp::load_tour(tour));
        REQUIRE_MSG(static_cast<long long>(p.objective()) == e.opt,
                    e.name + ": " + std::to_string(p.objective()) + " != " + std::to_string(e.opt));
        ++checked;
    }
    REQUIRE(checked >= 10);
}

TEST(tsp_neighbor_lists_are_nearest) {
    Tsp p(kData + "a280.tsp");
    for (int c = 0; c < p.n(); ++c) {
        int32_t best = INT32_MAX;
        for (int j = 0; j < p.n(); ++j)
            if (j != c) best = std::min(best, p.dist(c, j));
        const int* nb = p.neighbors(c);
        REQUIRE(p.dist(c, nb[0]) == best);
        for (int k = 1; k < Tsp::kNeighbors; ++k) REQUIRE(p.dist(c, nb[k - 1]) <= p.dist(c, nb[k]));
    }
}

TEST(tsp_delta_matches_full_recomputation) {
    {
        Tsp p(synthetic(12, 1));  // малий n: часті переходи через кінець масиву
        Rng rng(1);
        p.init(rng);
        test::check_delta(p, rng, 20000);
    }
    for (auto name : {"eil51", "a280", "pr1002"}) {
        Tsp p(kData + name + ".tsp");
        Rng rng(2);
        p.init(rng);
        test::check_delta(p, rng, name == std::string("pr1002") ? 2000 : 10000);
    }
}

TEST(tsp_moves_change_exactly_the_expected_edges) {
    for (int n : {12, 13, 40}) {
        Tsp p(synthetic(n, n));
        Rng rng(n);
        p.init(rng);
        int two = 0, orr = 0;
        for (int k = 0; k < 20000; ++k) {
            auto m = p.random_move(rng);
            const auto& t = p.tour();
            auto pos = [&](int c) { return int(std::find(t.begin(), t.end(), c) - t.begin()); };
            auto succ = [&](int c) { return t[(pos(c) + 1) % n]; };
            auto pred = [&](int c) { return t[(pos(c) + n - 1) % n]; };
            std::vector<Edge> rem, add;
            if (m.type == Tsp::MoveType::TwoOpt) {
                ++two;
                rem = {edge(m.a, succ(m.a)), edge(m.b, succ(m.b))};
                add = {edge(m.a, m.b), edge(succ(m.a), succ(m.b))};
            } else {
                ++orr;
                REQUIRE((pos(m.b) - pos(m.a) + n) % n == m.len - 1);
                const int pa = pred(m.a), nb = succ(m.b), v = succ(m.u);
                rem = {edge(pa, m.a), edge(m.b, nb), edge(m.u, v)};
                add = {edge(pa, nb), m.rev ? edge(m.u, m.b) : edge(m.u, m.a), m.rev ? edge(m.a, v) : edge(m.b, v)};
            }
            auto expected = edges(t);
            for (auto& e : rem) {
                auto it = expected.find(e);
                REQUIRE(it != expected.end());
                expected.erase(it);
            }
            for (auto& e : add) expected.insert(e);
            REQUIRE_MSG(expected != edges(t), "degenerate move generated");
            p.apply(m);
            REQUIRE(p.valid());
            REQUIRE(edges(p.tour()) == expected);
        }
        REQUIRE(two > 5000 && orr > 5000);
    }
}

TEST(tsp_snapshot_restore) {
    Tsp p(kData + "kroA100.tsp");
    Rng rng(5);
    p.init(rng);
    test::check_snapshot(p, rng, 1000);
}

TEST(tsp_descent_run_is_valid_and_reasonable) {
    RunConfig cfg{"tsp", kData + "kroA100.tsp", "descent", "", 0.2, 3};
    auto r = run_once<Tsp>(cfg);
    REQUIRE(r.valid);
    const double gap = 100.0 * (r.objective - 21282) / 21282;
    REQUIRE_MSG(gap >= 0 && gap < 20, "gap=" + std::to_string(gap));
}
