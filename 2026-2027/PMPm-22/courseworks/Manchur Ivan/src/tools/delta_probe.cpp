// Масштаб погіршень у локальному оптимумі — для вибору діапазонів сіток налаштування.
//   delta_probe <problem> <instance> [seed]
// Спуск 0.3 с, потім 200 000 випадкових ходів без застосування; друкує квантилі
// додатних дельт у одиницях scale() задачі (тих самих, що й параметри алгоритмів).
#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

#include "algorithms/descent.hpp"
#include "core/problem.hpp"
#include "problems/ahc001/ahc001.hpp"
#include "problems/ahc006/ahc006.hpp"
#include "problems/ahc032/ahc032.hpp"
#include "problems/ahc041/ahc041.hpp"
#include "problems/tsp/tsp.hpp"

template <class P>
int probe(const std::string& inst, uint64_t seed) {
    P p(inst);
    ls::Rng r0(seed, 0), r1(seed, 1);
    p.init(r0);
    ls::TimeBudget b(0.3);
    ls::Curve c;
    ls::Params prm;
    ls::Context ctx{r1, b, c, prm};
    ls::descent(p, ctx);
    std::vector<double> pos;
    for (int k = 0; k < 200000; ++k) {
        double d = p.delta(p.random_move(r1));
        if (d > 0) pos.push_back(d / ls::problem_scale(p));
    }
    std::sort(pos.begin(), pos.end());
    auto q = [&](double f) { return pos.empty() ? 0.0 : pos[static_cast<size_t>(f * (pos.size() - 1))]; };
    std::printf("{\"positive_frac\": %.4f, \"q10\": %.6g, \"q25\": %.6g, \"q50\": %.6g, \"q75\": %.6g, \"q90\": %.6g, \"cost\": %.10g}\n",
                pos.size() / 200000.0, q(0.1), q(0.25), q(0.5), q(0.75), q(0.9), p.cost());
    return 0;
}

int main(int argc, char** argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: delta_probe <problem> <instance> [seed]\n"); return 2; }
    const std::string pr = argv[1], in = argv[2];
    const uint64_t seed = argc > 3 ? std::stoull(argv[3]) : 0;
    if (pr == "tsp") return probe<ls::Tsp>(in, seed);
    if (pr == "ahc001") return probe<ls::Ahc001>(in, seed);
    if (pr == "ahc006") return probe<ls::Ahc006>(in, seed);
    if (pr == "ahc032") return probe<ls::Ahc032>(in, seed);
    if (pr == "ahc041") return probe<ls::Ahc041>(in, seed);
    std::fprintf(stderr, "unknown problem\n");
    return 2;
}
