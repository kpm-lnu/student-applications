#pragma once
// AHC001 «AtCoder Ad» (https://atcoder.jp/contests/ahc001/tasks/ahc001_a).
// У квадраті 10000×10000 розмістити n (50..200) прямокутників без перетинів;
// прямокутник i має містити клітинку (x_i, y_i) і мати площу s_i, близьку до r_i.
// p_i = 1 - (1 - min(r_i, s_i) / max(r_i, s_i))^2; score = round(1e9 · Σ p_i / n).
//
// cost = -1e9 · Σ p_i / n (без округлення; дельта — в одиницях score), objective = score.
// Стан завжди допустимий: генератор ходів повертає лише ходи, після яких
// прямокутник містить свою точку, лежить у квадраті й не перетинає інших.
// Функція сусідства: випадковий прямокутник i; з імовірністю kSlideProb —
// зсув цілком уздовж випадкової осі, інакше — зсув однієї випадкової сторони.
// Величина кроку лог-рівномірна в [1, kMaxStep], знак випадковий.
// Дельта O(1); перевірка допустимості O(n).
// Початковий розв'язок — квадрат 1×1 у точці кожної компанії (детермінований).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <ostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/rng.hpp"

namespace ls {

class Ahc001 {
public:
    static constexpr int W = 10000;
    static constexpr double kSlideProb = 0.25;
    static constexpr int kMaxStep = 1024;

    struct Rect {
        int x1, y1, x2, y2;
        int64_t area() const { return int64_t(x2 - x1) * (y2 - y1); }
    };
    struct Move {
        int i;
        Rect r;  // новий прямокутник i
    };
    using Snapshot = std::vector<Rect>;

    explicit Ahc001(const std::string& path) {
        std::ifstream in(path);
        if (!in) throw std::runtime_error("cannot open " + path);
        int n;
        if (!(in >> n) || n < 1 || n > 100000) throw std::runtime_error("ahc001: bad n");
        x_.resize(n), y_.resize(n), r_.resize(n);
        for (int i = 0; i < n; ++i) in >> x_[i] >> y_[i] >> r_[i];
        if (!in) throw std::runtime_error("ahc001: truncated input");
        n_ = n;
        rect_.resize(n_);
        init_trivial();
    }

    void init(Rng&) { init_trivial(); }

    double cost() const { return cost_; }

    double full_cost() const {
        double s = 0;
        for (int i = 0; i < n_; ++i) s += sat(i, rect_[i]);
        return -1e9 * s / n_;
    }

    Move random_move(Rng& rng) const {
        for (;;) {
            const int i = static_cast<int>(rng.below(n_));
            const Rect& cur = rect_[i];
            Rect r = cur;
            const int step = static_cast<int>(std::exp2(rng.uniform() * std::log2(double(kMaxStep))));
            const int d = (rng.next() & 1) ? step : -step;
            const bool axis_x = rng.next() & 1;
            if (rng.chance(kSlideProb)) {
                // зсув цілком: межі кроку, щоб лишитися в квадраті й накривати точку
                int lo, hi;
                if (axis_x) { lo = std::max(-cur.x1, x_[i] + 1 - cur.x2); hi = std::min(W - cur.x2, x_[i] - cur.x1); }
                else        { lo = std::max(-cur.y1, y_[i] + 1 - cur.y2); hi = std::min(W - cur.y2, y_[i] - cur.y1); }
                const int dd = std::min(std::max(d, lo), hi);
                if (dd == 0) continue;
                if (axis_x) { r.x1 += dd; r.x2 += dd; } else { r.y1 += dd; r.y2 += dd; }
            } else {
                const bool low_side = rng.next() & 1;  // x1/y1 чи x2/y2
                // допустимі межі сторони: [0, точка] для нижньої, [точка+1, W] для верхньої
                if (axis_x) {
                    if (low_side) r.x1 = clamp(cur.x1 + d, 0, x_[i]);
                    else          r.x2 = clamp(cur.x2 + d, x_[i] + 1, W);
                } else {
                    if (low_side) r.y1 = clamp(cur.y1 + d, 0, y_[i]);
                    else          r.y2 = clamp(cur.y2 + d, y_[i] + 1, W);
                }
                if (r.x1 == cur.x1 && r.x2 == cur.x2 && r.y1 == cur.y1 && r.y2 == cur.y2) continue;
            }
            if (overlaps_any(i, r)) continue;
            return {i, r};
        }
    }

    double delta(const Move& m) const { return -1e9 * (sat(m.i, m.r) - sat(m.i, rect_[m.i])) / n_; }

    void apply(const Move& m) {
        cost_ += delta(m);
        rect_[m.i] = m.r;
    }

    Snapshot snapshot() const { return rect_; }
    void restore(const Snapshot& s) {
        rect_ = s;
        cost_ = full_cost();
    }

    bool valid() const {
        for (int i = 0; i < n_; ++i) {
            const Rect& a = rect_[i];
            if (a.x1 < 0 || a.y1 < 0 || a.x2 > W || a.y2 > W || a.x1 >= a.x2 || a.y1 >= a.y2) return false;
            if (!(a.x1 <= x_[i] && x_[i] < a.x2 && a.y1 <= y_[i] && y_[i] < a.y2)) return false;
            for (int j = 0; j < i; ++j)
                if (intersect(a, rect_[j])) return false;
        }
        return true;
    }

    // Офіційний score (з повного перерахунку, з округленням як у tools/vis).
    double objective() const { return std::round(-full_cost()); }

    void write_solution(std::ostream& os) const {
        for (const auto& a : rect_) os << a.x1 << ' ' << a.y1 << ' ' << a.x2 << ' ' << a.y2 << '\n';
    }

    int n() const { return n_; }
    const std::vector<Rect>& rects() const { return rect_; }

private:
    static int clamp(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }
    static bool intersect(const Rect& a, const Rect& b) {
        return std::min(a.x2, b.x2) > std::max(a.x1, b.x1) && std::min(a.y2, b.y2) > std::max(a.y1, b.y1);
    }
    bool overlaps_any(int i, const Rect& r) const {
        for (int j = 0; j < n_; ++j)
            if (j != i && intersect(r, rect_[j])) return true;
        return false;
    }
    double sat(int i, const Rect& a) const {
        const double s = a.area(), want = static_cast<double>(r_[i]);
        const double q = std::min(s, want) / std::max(s, want);
        return 1.0 - (1.0 - q) * (1.0 - q);
    }
    void init_trivial() {
        for (int i = 0; i < n_; ++i) rect_[i] = {x_[i], y_[i], x_[i] + 1, y_[i] + 1};
        cost_ = full_cost();
    }

    int n_ = 0;
    std::vector<int> x_, y_;
    std::vector<int64_t> r_;
    std::vector<Rect> rect_;
    double cost_ = 0;
};

}  // namespace ls
