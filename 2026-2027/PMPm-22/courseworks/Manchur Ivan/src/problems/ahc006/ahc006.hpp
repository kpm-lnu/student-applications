#pragma once
// AHC006 «Food Delivery» (https://atcoder.jp/contests/ahc006/tasks/ahc006_a).
// З 1000 замовлень (ресторан -> адреса) вибрати рівно 50 і побудувати маршрут
// з офісу (400, 400) назад в офіс, у якому кожен ресторан відвідано раніше за
// відповідну адресу. Відстань — манхеттенська; T — довжина маршруту;
// score = round(1e8 / (1000 + T)).
//
// Подання: послідовність 2·50 зупинок; зупинка s = 2·o + t (t = 0 — ресторан,
// t = 1 — адреса замовлення o). cost = T (мінімізація), objective = score.
// Функція сусідства:
//  * з імовірністю kRelocateProb — перенести одну зупинку на іншу позицію,
//    не порушуючи порядку «ресторан раніше за адресу»;
//  * інакше — замінити вибране замовлення o на невибране q з kSimilar найбільш
//    схожих на o (за d(ресторани) + d(адреси)); зупинки q стають на місця зупинок o.
// Дельта O(1), застосування O(довжини маршруту) = O(100).
// Початковий розв'язок — випадкові 50 замовлень у випадковому допустимому порядку.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <ostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "core/rng.hpp"

namespace ls {

class Ahc006 {
public:
    static constexpr int kPick = 50;          // скільки замовлень вибрати
    static constexpr int kDepot = 400;        // офіс (400, 400)
    static constexpr double kRelocateProb = 0.5;
    static constexpr int kSimilar = 20;

    enum class MoveType : uint8_t { Relocate, Replace };
    struct Move {
        MoveType type;
        // Relocate: зупинка на позиції i переноситься так, що в маршруті без неї
        //           вона стає на позицію j.
        // Replace:  замовлення o замінюється на q.
        int i, j;
        int o, q;
    };
    using Snapshot = std::vector<int>;  // маршрут (зупинки)

    explicit Ahc006(const std::string& path) {
        std::ifstream in(path);
        if (!in) throw std::runtime_error("cannot open " + path);
        int a, b, c, d;
        while (in >> a >> b >> c >> d) {
            px_.push_back(a), py_.push_back(b);  // зупинка 2o
            px_.push_back(c), py_.push_back(d);  // зупинка 2o+1
        }
        n_orders_ = static_cast<int>(px_.size() / 2);
        if (n_orders_ < kPick + 1) throw std::runtime_error("ahc006: too few orders");
        build_similar();
        selected_.assign(n_orders_, 0);
        pos_.assign(2 * n_orders_, -1);
        route_.clear();
        for (int o = 0; o < kPick; ++o) route_.push_back(2 * o), route_.push_back(2 * o + 1);
        sync();
    }

    void init(Rng& rng) {
        std::vector<int> orders(n_orders_);
        for (int o = 0; o < n_orders_; ++o) orders[o] = o;
        rng.shuffle(orders);
        route_.clear();
        for (int k = 0; k < kPick; ++k) route_.push_back(2 * orders[k]), route_.push_back(2 * orders[k] + 1);
        rng.shuffle(route_);
        // виправити порядок: для кожного замовлення ресторан має стояти раніше за адресу
        std::vector<int> first(n_orders_, -1);
        for (int k = 0; k < static_cast<int>(route_.size()); ++k) {
            const int o = route_[k] / 2;
            if (first[o] == -1) first[o] = k;
            else if (route_[first[o]] % 2 == 1) std::swap(route_[first[o]], route_[k]);
        }
        sync();
    }

    double cost() const { return static_cast<double>(cost_); }

    double full_cost() const {
        int64_t t = 0;
        int x = kDepot, y = kDepot;
        for (int s : route_) {
            t += std::abs(px_[s] - x) + std::abs(py_[s] - y);
            x = px_[s], y = py_[s];
        }
        return static_cast<double>(t + std::abs(kDepot - x) + std::abs(kDepot - y));
    }

    Move random_move(Rng& rng) const {
        const int L = len();
        for (;;) {
            if (rng.chance(kRelocateProb)) {
                const int i = static_cast<int>(rng.below(L));
                const int s = route_[i];
                const int mate = pos_[s ^ 1];
                // допустимі позиції j у маршруті без зупинки i (довжина L - 1, вставка перед j, j ∈ [0, L-1])
                int lo = 0, hi = L - 1;
                if (s % 2 == 0) hi = mate - 1;  // ресторан: перед адресою (індекс адреси після видалення = mate - 1)
                else lo = mate + 1;             // адреса: після ресторану (індекс не зсувається, бо mate < i)
                if (lo > hi) continue;
                const int j = lo + static_cast<int>(rng.below(hi - lo + 1));
                if (j == i) continue;  // та сама позиція — вироджений хід
                return {MoveType::Relocate, i, j, -1, -1};
            }
            const int o = route_[rng.below(L)] / 2;
            const int q = similar_[o * kSimilar + rng.below(kSimilar)];
            if (selected_[q]) continue;
            return {MoveType::Replace, -1, -1, o, q};
        }
    }

    double delta(const Move& m) const { return static_cast<double>(delta_int(m)); }

    void apply(const Move& m) {
        cost_ += delta_int(m);
        if (m.type == MoveType::Relocate) {
            const int s = route_[m.i];
            route_.erase(route_.begin() + m.i);
            route_.insert(route_.begin() + m.j, s);
            const int a = std::min(m.i, m.j), b = std::max(m.i, m.j);
            for (int k = a; k <= b; ++k) pos_[route_[k]] = k;
        } else {
            const int pi = pos_[2 * m.o], di = pos_[2 * m.o + 1];
            route_[pi] = 2 * m.q;
            route_[di] = 2 * m.q + 1;
            pos_[2 * m.o] = pos_[2 * m.o + 1] = -1;
            pos_[2 * m.q] = pi;
            pos_[2 * m.q + 1] = di;
            selected_[m.o] = 0;
            selected_[m.q] = 1;
        }
    }

    Snapshot snapshot() const { return route_; }
    void restore(const Snapshot& s) {
        route_ = s;
        sync();
    }

    bool valid() const {
        if (len() != 2 * kPick) return false;
        std::vector<int> seen(2 * n_orders_, -1);
        for (int k = 0; k < len(); ++k) {
            const int s = route_[k];
            if (s < 0 || s >= 2 * n_orders_ || seen[s] != -1 || pos_[s] != k) return false;
            seen[s] = k;
        }
        int cnt = 0;
        for (int o = 0; o < n_orders_; ++o) {
            const bool p = seen[2 * o] != -1, d = seen[2 * o + 1] != -1;
            if (p != d || p != static_cast<bool>(selected_[o])) return false;
            if (p && seen[2 * o] > seen[2 * o + 1]) return false;
            cnt += p;
        }
        return cnt == kPick;
    }

    double objective() const { return std::round(1e8 / (1000.0 + static_cast<double>(cost_))); }

    void write_solution(std::ostream& os) const {
        os << kPick;
        for (int s : route_)
            if (s % 2 == 0) os << ' ' << s / 2 + 1;
        os << '\n' << len() + 2 << ' ' << kDepot << ' ' << kDepot;
        for (int s : route_) os << ' ' << px_[s] << ' ' << py_[s];
        os << ' ' << kDepot << ' ' << kDepot << '\n';
    }

    const std::vector<int>& route() const { return route_; }

private:
    int len() const { return static_cast<int>(route_.size()); }
    // координати k-ї точки повного маршруту з офісом на кінцях (k ∈ [-1, L])
    int dist_xy(int x1, int y1, int x2, int y2) const { return std::abs(x1 - x2) + std::abs(y1 - y2); }
    int d(int s, int t) const {  // s, t — зупинки або -1 (офіс)
        const int x1 = s < 0 ? kDepot : px_[s], y1 = s < 0 ? kDepot : py_[s];
        const int x2 = t < 0 ? kDepot : px_[t], y2 = t < 0 ? kDepot : py_[t];
        return dist_xy(x1, y1, x2, y2);
    }
    int at(int k) const { return (k < 0 || k >= len()) ? -1 : route_[k]; }

    int64_t delta_int(const Move& m) const {
        if (m.type == MoveType::Relocate) {
            const int s = route_[m.i];
            const int prev = at(m.i - 1), next = at(m.i + 1);
            int64_t dl = int64_t(d(prev, next)) - d(prev, s) - d(s, next);
            // сусіди вставки в маршруті без i: елементи з індексами j-1 і j (у скороченому)
            auto reduced = [&](int k) { return k < m.i ? at(k) : at(k + 1); };
            const int a = reduced(m.j - 1), b = (m.j <= len() - 2) ? reduced(m.j) : -1;
            dl += int64_t(d(a, s)) + d(s, b) - d(a, b);
            return dl;
        }
        // Replace: зупинки o на позиціях pi < di замінюються зупинками q
        const int pi = pos_[2 * m.o], di = pos_[2 * m.o + 1];
        auto old_at = [&](int k) { return at(k); };
        auto new_at = [&](int k) { return k == pi ? 2 * m.q : (k == di ? 2 * m.q + 1 : at(k)); };
        // ребра (k, k+1), що торкаються pi або di
        int edges[4] = {pi - 1, pi, di - 1, di}, ne = 4;
        if (di == pi + 1) { edges[2] = di; ne = 3; }  // ребро (pi, di) — спільне
        int64_t dl = 0;
        for (int e = 0; e < ne; ++e) {
            const int k = edges[e];
            dl += int64_t(d(new_at(k), new_at(k + 1))) - d(old_at(k), old_at(k + 1));
        }
        return dl;
    }

    void sync() {
        std::fill(pos_.begin(), pos_.end(), -1);
        std::fill(selected_.begin(), selected_.end(), 0);
        for (int k = 0; k < len(); ++k) {
            pos_[route_[k]] = k;
            selected_[route_[k] / 2] = 1;
        }
        cost_ = static_cast<int64_t>(full_cost());
    }

    void build_similar() {
        similar_.resize(static_cast<size_t>(n_orders_) * kSimilar);
        std::vector<std::pair<int, int>> cand;
        for (int o = 0; o < n_orders_; ++o) {
            cand.clear();
            for (int q = 0; q < n_orders_; ++q)
                if (q != o) cand.push_back({d(2 * o, 2 * q) + d(2 * o + 1, 2 * q + 1), q});
            std::partial_sort(cand.begin(), cand.begin() + kSimilar, cand.end());
            for (int t = 0; t < kSimilar; ++t) similar_[o * kSimilar + t] = cand[t].second;
        }
    }

    int n_orders_ = 0;
    std::vector<int> px_, py_;
    std::vector<int> similar_;
    std::vector<int> route_, pos_;
    std::vector<char> selected_;
    int64_t cost_ = 0;
};

}  // namespace ls
