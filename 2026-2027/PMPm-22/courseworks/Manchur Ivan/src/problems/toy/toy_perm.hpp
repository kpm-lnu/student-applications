#pragma once
// Іграшкова задача для перевірки каркаса (етап 0): перестановка p довжини n,
// cost = sum_i |p[i] - i|, хід — обмін двох позицій. Оптимум 0 (тотожна
// перестановка). Не входить у бенчмарк; використовується в тестах і smoke-запусках.
// Екземпляр задається числом n (наприклад, --instance 1000).
#include <cstdlib>
#include <ostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/rng.hpp"

namespace ls {

class ToyPerm {
public:
    struct Move {
        int i, j;
    };
    using Snapshot = std::vector<int>;

    explicit ToyPerm(const std::string& instance) {
        size_t pos = 0;
        long n = std::stol(instance, &pos);
        if (pos != instance.size() || n < 2) throw std::invalid_argument("toy: instance must be n >= 2");
        n_ = static_cast<int>(n);
        p_.resize(n_);
    }

    void init(Rng& rng) {
        for (int i = 0; i < n_; ++i) p_[i] = i;
        rng.shuffle(p_);
        cost_ = full_cost();
    }

    double cost() const { return cost_; }

    double full_cost() const {
        long long c = 0;
        for (int i = 0; i < n_; ++i) c += std::abs(p_[i] - i);
        return static_cast<double>(c);
    }

    Move random_move(Rng& rng) const {
        int i = static_cast<int>(rng.below(n_));
        int j = static_cast<int>(rng.below(n_ - 1));
        if (j >= i) ++j;
        return {i, j};
    }

    double delta(const Move& m) const {
        const int a = p_[m.i], b = p_[m.j];
        return static_cast<double>(std::abs(b - m.i) + std::abs(a - m.j) - std::abs(a - m.i) -
                                   std::abs(b - m.j));
    }

    void apply(const Move& m) {
        cost_ += delta(m);
        std::swap(p_[m.i], p_[m.j]);
    }

    Snapshot snapshot() const { return p_; }
    void restore(const Snapshot& s) {
        p_ = s;
        cost_ = full_cost();
    }

    bool valid() const {
        std::vector<char> seen(n_, 0);
        for (int x : p_) {
            if (x < 0 || x >= n_ || seen[x]) return false;
            seen[x] = 1;
        }
        return true;
    }

    double objective() const { return cost_; }

    void write_solution(std::ostream& os) const {
        for (int i = 0; i < n_; ++i) os << p_[i] << (i + 1 < n_ ? ' ' : '\n');
    }

private:
    int n_ = 0;
    std::vector<int> p_;
    double cost_ = 0;
};

}  // namespace ls
