#pragma once
// AHC041 «Christmas Tree Cutting» (https://atcoder.jp/contests/ahc041/tasks/ahc041_a).
// Планарний граф G (N = 1000 вершин), краса A_v. Розбити вершини на кореневі
// дерева з ребрами з G і висотою ≤ H (H = 10); score = 1 + Σ_v (h_v + 1) · A_v.
//
// Подання: масив батьків parent (-1 — корінь), списки дітей, глибини.
// cost = -score, objective = score.
// Стан завжди допустимий. Функція сусідства: випадкова вершина v перепідвішується
// (разом із піддеревом) до випадкового сусіда u у G (u ≠ parent[v]) або, з
// імовірністю kRootProb, стає коренем. Хід відкидається генератором, якщо u лежить
// у піддереві v (цикл) або висота перевищила б H.
// Дельта = (нова глибина v - стара) · (сума A у піддереві v); генерація ходу —
// O(розмір піддерева + H), застосування — O(розмір піддерева).
// Початковий розв'язок — кожна вершина є окремим коренем (детермінований).
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <ostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/rng.hpp"

namespace ls {

class Ahc041 {
public:
    static constexpr double kRootProb = 0.05;

    struct Move {
        int v, u;       // нового батька u (-1 — корінь)
        int dd;         // зміна глибини піддерева v
        int64_t sub_a;  // сума A у піддереві v
    };
    using Snapshot = std::vector<int>;  // parent

    explicit Ahc041(const std::string& path) {
        std::ifstream in(path);
        if (!in) throw std::runtime_error("cannot open " + path);
        int m;
        if (!(in >> n_ >> m >> h_) || n_ < 2 || m < 1 || h_ < 0) throw std::runtime_error("ahc041: bad header");
        a_.resize(n_);
        for (auto& v : a_) in >> v;
        adj_.assign(n_, {});
        for (int e = 0; e < m; ++e) {
            int u, v;
            in >> u >> v;
            if (u < 0 || v < 0 || u >= n_ || v >= n_ || u == v) throw std::runtime_error("ahc041: bad edge");
            adj_[u].push_back(v);
            adj_[v].push_back(u);
        }
        if (!in) throw std::runtime_error("ahc041: truncated input");  // координати не потрібні
        for (auto& l : adj_) std::sort(l.begin(), l.end());
        parent_.resize(n_);
        depth_.resize(n_);
        children_.resize(n_);
        init_roots();
    }

    void init(Rng&) { init_roots(); }

    double cost() const { return static_cast<double>(cost_); }

    double full_cost() const {
        // глибини — з масиву батьків (незалежно від depth_)
        int64_t sc = 1;
        for (int v = 0; v < n_; ++v) {
            int d = 0;
            for (int x = parent_[v]; x != -1 && d <= n_; x = parent_[x]) ++d;
            sc += int64_t(d + 1) * a_[v];
        }
        return static_cast<double>(-sc);
    }

    Move random_move(Rng& rng) const {
        for (;;) {
            const int v = static_cast<int>(rng.below(n_));
            int u;
            if (rng.chance(kRootProb)) {
                u = -1;
            } else {
                const auto& nb = adj_[v];
                u = nb[rng.below(nb.size())];
            }
            if (u == parent_[v]) continue;
            const int new_depth = u == -1 ? 0 : depth_[u] + 1;
            if (new_depth > h_) continue;
            if (u != -1 && in_subtree(u, v)) continue;
            int64_t sub_a;
            const int height = subtree_info(v, sub_a);  // max(глибина) - depth[v]
            if (new_depth + height > h_) continue;
            return {v, u, new_depth - depth_[v], sub_a};
        }
    }

    double delta(const Move& m) const { return static_cast<double>(-int64_t(m.dd) * m.sub_a); }

    void apply(const Move& m) {
        cost_ -= int64_t(m.dd) * m.sub_a;
        const int old = parent_[m.v];
        if (old != -1) {
            auto& ch = children_[old];
            auto it = std::find(ch.begin(), ch.end(), m.v);
            *it = ch.back();
            ch.pop_back();
        }
        parent_[m.v] = m.u;
        if (m.u != -1) children_[m.u].push_back(m.v);
        // оновити глибини піддерева
        stack_.clear();
        stack_.push_back(m.v);
        while (!stack_.empty()) {
            const int x = stack_.back();
            stack_.pop_back();
            depth_[x] += m.dd;
            for (int c : children_[x]) stack_.push_back(c);
        }
    }

    Snapshot snapshot() const { return parent_; }
    void restore(const Snapshot& s) {
        parent_ = s;
        rebuild();
    }

    bool valid() const {
        for (int v = 0; v < n_; ++v) {
            const int p = parent_[v];
            if (p == -1) continue;
            if (p < 0 || p >= n_ || !std::binary_search(adj_[v].begin(), adj_[v].end(), p)) return false;
        }
        for (int v = 0; v < n_; ++v) {  // ациклічність і висота
            int d = 0;
            for (int x = parent_[v]; x != -1; x = parent_[x])
                if (++d > h_) return false;
            if (d != depth_[v]) return false;
        }
        return true;
    }

    double objective() const { return static_cast<double>(-cost_); }

    void write_solution(std::ostream& os) const {
        for (int v = 0; v < n_; ++v) os << parent_[v] << (v + 1 < n_ ? ' ' : '\n');
    }

    int n() const { return n_; }
    int height_limit() const { return h_; }
    const std::vector<int>& parents() const { return parent_; }

private:
    bool in_subtree(int u, int v) const {  // чи лежить u у піддереві v (підйом ≤ H кроків)
        for (int x = u; x != -1; x = parent_[x])
            if (x == v) return true;
        return false;
    }

    int subtree_info(int v, int64_t& sum_a) const {
        sum_a = 0;
        int maxd = depth_[v];
        stack_.clear();
        stack_.push_back(v);
        while (!stack_.empty()) {
            const int x = stack_.back();
            stack_.pop_back();
            sum_a += a_[x];
            maxd = std::max(maxd, depth_[x]);
            for (int c : children_[x]) stack_.push_back(c);
        }
        return maxd - depth_[v];
    }

    void init_roots() {
        std::fill(parent_.begin(), parent_.end(), -1);
        rebuild();
    }

    void rebuild() {
        for (auto& c : children_) c.clear();
        for (int v = 0; v < n_; ++v)
            if (parent_[v] != -1) children_[parent_[v]].push_back(v);
        for (int v = 0; v < n_; ++v) {
            int d = 0;
            for (int x = parent_[v]; x != -1 && d <= n_; x = parent_[x]) ++d;
            depth_[v] = d;
        }
        cost_ = static_cast<int64_t>(full_cost());
    }

    int n_ = 0, h_ = 0;
    std::vector<int64_t> a_;
    std::vector<std::vector<int>> adj_;
    std::vector<int> parent_, depth_;
    std::vector<std::vector<int>> children_;
    int64_t cost_ = 0;
    mutable std::vector<int> stack_;
};

}  // namespace ls
