#pragma once
// AHC032 «Mod Stamp» (https://atcoder.jp/contests/ahc032/tasks/ahc032_a).
// Дошка N×N (N = 9) з числами a; M = 20 штампів 3×3; не більше K = 81 натискань.
// Score = Σ (b_ij mod 998244353), де b — дошка після всіх натискань.
// Порядок натискань не впливає на результат.
//
// Подання: K слотів, кожен — порожній або натискання (m, p, q).
// cost = -score (мінімізація), objective = score.
// Функція сусідства: випадковий слот k, далі з імовірністю 1/2 —
//   «новий штамп»: залишити позицію, змінити штамп (порожній слот отримує випадкове натискання);
//   інакше «нове натискання»: випадкове (m, p, q), з імовірністю kEmptyProb — порожній слот.
// Дельта — за ≤ 18 клітинками, O(1).
#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <ostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/rng.hpp"

namespace ls {

class Ahc032 {
public:
    static constexpr int64_t MOD = 998244353;
    static constexpr double kEmptyProb = 0.05;

    struct Op {
        int8_t m = -1, p = 0, q = 0;  // m = -1 — порожній слот
        bool empty() const { return m < 0; }
    };
    struct Move {
        int k;   // слот
        Op op;   // новий вміст слота
    };
    using Snapshot = std::vector<Op>;

    explicit Ahc032(const std::string& path) {
        std::ifstream in(path);
        if (!in) throw std::runtime_error("cannot open " + path);
        if (!(in >> n_ >> m_ >> k_)) throw std::runtime_error("ahc032: bad header");
        if (n_ < 3 || n_ > 64 || m_ < 1 || m_ > 127 || k_ < 1) throw std::runtime_error("ahc032: bad sizes");
        a_.resize(n_ * n_);
        for (auto& v : a_) in >> v;
        s_.resize(m_);
        for (auto& st : s_)
            for (auto& v : st) in >> v;
        if (!in) throw std::runtime_error("ahc032: truncated input");
        slots_.assign(k_, Op{});
        b_ = a_;
        cost_ = static_cast<int64_t>(full_cost());
        scratch_.assign(b_.size(), 0);
        mark_.assign(b_.size(), 0);
    }

    void init(Rng& rng) {
        for (auto& o : slots_) o = random_op(rng);
        recompute_board();
        cost_ = static_cast<int64_t>(full_cost());
    }

    double cost() const { return static_cast<double>(cost_); }

    double full_cost() const {
        std::vector<int64_t> b = a_;
        for (const auto& o : slots_)
            if (!o.empty()) stamp(b, o, +1);
        int64_t sc = 0;
        for (auto v : b) sc += v;
        return static_cast<double>(-sc);
    }

    Move random_move(Rng& rng) const {
        for (;;) {
            Move mv{static_cast<int>(rng.below(k_)), Op{}};
            const Op& cur = slots_[mv.k];
            if (rng.next() & 1) {
                if (cur.empty()) mv.op = random_op(rng);
                else { mv.op = cur; mv.op.m = static_cast<int8_t>(rng.below(m_)); }
            } else {
                mv.op = rng.chance(kEmptyProb) ? Op{} : random_op(rng);
            }
            if (!same(mv.op, cur)) return mv;  // вироджені ходи не генеруємо
        }
    }

    double delta(const Move& mv) const { return static_cast<double>(delta_int(mv)); }

    void apply(const Move& mv) {
        cost_ += delta_int(mv);
        const Op old = slots_[mv.k];
        if (!old.empty()) stamp(b_, old, -1);
        if (!mv.op.empty()) stamp(b_, mv.op, +1);
        slots_[mv.k] = mv.op;
    }

    Snapshot snapshot() const { return slots_; }
    void restore(const Snapshot& s) {
        slots_ = s;
        recompute_board();
        cost_ = static_cast<int64_t>(full_cost());
    }

    bool valid() const {
        if (static_cast<int>(slots_.size()) != k_) return false;
        for (const auto& o : slots_)
            if (!o.empty() && (o.m >= m_ || o.p < 0 || o.q < 0 || o.p > n_ - 3 || o.q > n_ - 3)) return false;
        return true;
    }

    double objective() const { return static_cast<double>(-cost_); }

    void write_solution(std::ostream& os) const {
        int L = 0;
        for (const auto& o : slots_) L += !o.empty();
        os << L << '\n';
        for (const auto& o : slots_)
            if (!o.empty()) os << int(o.m) << ' ' << int(o.p) << ' ' << int(o.q) << '\n';
    }

private:
    Op random_op(Rng& rng) const {
        return Op{static_cast<int8_t>(rng.below(m_)), static_cast<int8_t>(rng.below(n_ - 2)),
                  static_cast<int8_t>(rng.below(n_ - 2))};
    }
    static bool same(const Op& x, const Op& y) {
        return x.m == y.m && (x.empty() || (x.p == y.p && x.q == y.q));
    }

    // sign = +1: додати штамп; -1: відняти. Значення лишаються в [0, MOD).
    void stamp(std::vector<int64_t>& b, const Op& o, int sign) const {
        const auto& st = s_[o.m];
        for (int x = 0; x < 3; ++x)
            for (int y = 0; y < 3; ++y) {
                int64_t& v = b[(o.p + x) * n_ + (o.q + y)];
                v += sign * st[x * 3 + y];
                if (v >= MOD) v -= MOD;
                else if (v < 0) v += MOD;
            }
    }

    int64_t delta_int(const Move& mv) const {
        // Тимчасово змінюємо копії ≤ 18 клітинок (через «подряпину» scratch_).
        const Op old = slots_[mv.k];
        int touched[18], nt = 0;
        auto touch = [&](int idx) {
            if (mark_[idx] != epoch_) { mark_[idx] = epoch_; scratch_[idx] = b_[idx]; touched[nt++] = idx; }
        };
        if (++epoch_ == 0) { std::fill(mark_.begin(), mark_.end(), 0); epoch_ = 1; }
        auto add = [&](const Op& o, int sign) {
            const auto& st = s_[o.m];
            for (int x = 0; x < 3; ++x)
                for (int y = 0; y < 3; ++y) {
                    const int idx = (o.p + x) * n_ + (o.q + y);
                    touch(idx);
                    int64_t& v = scratch_[idx];
                    v += sign * st[x * 3 + y];
                    if (v >= MOD) v -= MOD;
                    else if (v < 0) v += MOD;
                }
        };
        if (!old.empty()) add(old, -1);
        if (!mv.op.empty()) add(mv.op, +1);
        int64_t d = 0;
        for (int t = 0; t < nt; ++t) d += scratch_[touched[t]] - b_[touched[t]];
        return -d;  // cost = -score
    }

    void recompute_board() {
        b_ = a_;
        for (const auto& o : slots_)
            if (!o.empty()) stamp(b_, o, +1);
    }

    int n_ = 0, m_ = 0, k_ = 0;
    std::vector<int64_t> a_;
    std::vector<std::array<int64_t, 9>> s_;
    std::vector<Op> slots_;
    std::vector<int64_t> b_;
    int64_t cost_ = 0;
    // робочі масиви для delta (не частина стану)
    mutable std::vector<int64_t> scratch_;
    mutable std::vector<uint32_t> mark_;
    mutable uint32_t epoch_ = 0;
};

}  // namespace ls
