#pragma once
// Симетрична задача комівояжера (TSPLIB). Інтерфейс — див. core/problem.hpp.
//
// Подання: масив туру tour_[позиція] = місто і зворотний pos_[місто] = позиція.
// Матриця відстаней (int32) і списки K найближчих сусідів будуються під час
// завантаження (поза бюджетом часу).
//
// Функція сусідства (однакова для всіх алгоритмів):
//  * 2-opt з ймовірністю kTwoOptProb: випадкове місто a, b — випадковий із K
//    найближчих сусідів a; нове ребро (a, b) і ребро між їхніми наступниками
//    (або попередниками — напрям випадковий). Дельта O(1), застосування —
//    розворот коротшої з двох частин туру, O(min(len, n - len)).
//  * Or-opt інакше: сегмент довжиною 1..3, що починається або закінчується в
//    випадковому місті a, переноситься (можливо, розвернутим) так, щоб a стало
//    сусідом c — випадкового з K найближчих сусідів a. Дельта O(1), застосування —
//    три розвороти, O(L + коротша частина туру).
// Вироджені ходи (що не змінюють тур) не генеруються.
#include <algorithm>
#include <cstdint>
#include <ostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "core/rng.hpp"
#include "problems/tsp/tsplib.hpp"

namespace ls {

class Tsp {
public:
    static constexpr int kNeighbors = 10;      // K найближчих сусідів
    static constexpr double kTwoOptProb = 0.5; // частка ходів 2-opt (решта — Or-opt)
    static constexpr int kMaxOrLen = 3;        // максимальна довжина сегмента Or-opt
    static constexpr int kMaxCities = 20000;   // обмеження матриці відстаней

    enum class MoveType : uint8_t { TwoOpt, OrOpt };

    struct Move {
        MoveType type;
        // TwoOpt: видалити (a, succ a), (b, succ b); додати (a, b), (succ a, succ b).
        // OrOpt: сегмент a..b (вперед) довжиною len вставити між u і succ(u);
        //        rev — вставити розвернутим (u, b..a, succ u).
        int a, b, u;
        uint8_t len;
        bool rev;
    };
    using Snapshot = std::vector<int>;

    explicit Tsp(const std::string& path) : Tsp(tsp::load_tsplib(path)) {}

    explicit Tsp(const tsp::Instance& inst) : n_(inst.n()), name_(inst.name) {
        if (n_ <= kNeighbors) throw std::invalid_argument("tsp: need more cities than kNeighbors");
        if (n_ > kMaxCities) throw std::invalid_argument("tsp: too many cities for distance matrix");
        dist_.assign(static_cast<size_t>(n_) * n_, 0);
        for (int i = 0; i < n_; ++i)
            for (int j = i + 1; j < n_; ++j)
                dist_[idx(i, j)] = dist_[idx(j, i)] = tsp::distance(inst, i, j);
        build_neighbors();
        tour_.resize(n_);
        pos_.resize(n_);
        for (int i = 0; i < n_; ++i) tour_[i] = pos_[i] = i;
        cost_ = compute_cost();
    }

    // ---- інтерфейс задачі ----

    // Початковий розв'язок: випадкова перестановка.
    void init(Rng& rng) {
        for (int i = 0; i < n_; ++i) tour_[i] = i;
        rng.shuffle(tour_);
        sync_pos();
        cost_ = compute_cost();
    }

    double cost() const { return static_cast<double>(cost_); }
    double full_cost() const { return static_cast<double>(compute_cost()); }

    Move random_move(Rng& rng) const {
        for (;;) {
            const int a = static_cast<int>(rng.below(n_));
            const int c = neigh_[a * kNeighbors + rng.below(kNeighbors)];
            if (rng.uniform() < kTwoOptProb) {
                // нове ребро (a, c): через наступників або через попередників
                Move m{MoveType::TwoOpt, a, c, 0, 0, false};
                if (rng.next() & 1) { m.a = pred(a); m.b = pred(c); }
                if (m.a == m.b || succ(m.a) == m.b || succ(m.b) == m.a) continue;
                return m;
            }
            const int len = 1 + static_cast<int>(rng.below(kMaxOrLen));
            const bool a_is_last = rng.next() & 1;   // a — кінець сегмента, а не початок
            const bool insert_before_c = rng.next() & 1;  // вставка в ребро (pred c, c), а не (c, succ c)
            Move m{MoveType::OrOpt, a, a, 0, static_cast<uint8_t>(len), false};
            if (a_is_last) m.a = at(pos_[a] - (len - 1));
            else m.b = at(pos_[a] + (len - 1));
            m.u = insert_before_c ? pred(c) : c;
            m.rev = a_is_last != insert_before_c;  // так, щоб a опинилось поруч із c
            if (in_segment(m.u, m.a, len) || in_segment(succ(m.u), m.a, len)) continue;
            return m;
        }
    }

    double delta(const Move& m) const { return static_cast<double>(delta_int(m)); }

    void apply(const Move& m) {
        cost_ += delta_int(m);
        if (m.type == MoveType::TwoOpt) apply_two_opt(m);
        else apply_or_opt(m);
    }

    Snapshot snapshot() const { return tour_; }
    void restore(const Snapshot& s) {
        tour_ = s;
        sync_pos();
        cost_ = compute_cost();
    }

    bool valid() const {
        if (static_cast<int>(tour_.size()) != n_) return false;
        std::vector<char> seen(n_, 0);
        for (int i = 0; i < n_; ++i) {
            const int c = tour_[i];
            if (c < 0 || c >= n_ || seen[c] || pos_[c] != i) return false;
            seen[c] = 1;
        }
        return true;
    }

    double objective() const { return static_cast<double>(cost_); }  // довжина туру

    // Тур: номери міст (1-індексовані, як у TSPLIB), по одному на рядок.
    void write_solution(std::ostream& os) const {
        for (int c : tour_) os << c + 1 << '\n';
    }

    // Одиниця параметрів алгоритмів: середня відстань до найближчого сусіда.
    // Відстані в екземплярах TSPLIB відрізняються в сотні разів, тож абсолютні
    // T0 / поріг / рівень не переносилися б між екземплярами.
    double scale() const { return scale_; }

    // ---- допоміжне (тести, ініціалізація) ----

    int n() const { return n_; }
    const std::string& name() const { return name_; }
    int32_t dist(int i, int j) const { return dist_[idx(i, j)]; }
    const std::vector<int>& tour() const { return tour_; }
    const int* neighbors(int c) const { return &neigh_[c * kNeighbors]; }

    void set_tour(const std::vector<int>& t) {
        if (static_cast<int>(t.size()) != n_) throw std::invalid_argument("tsp: tour size mismatch");
        tour_ = t;
        sync_pos();
        if (!valid()) throw std::invalid_argument("tsp: tour is not a permutation");
        cost_ = compute_cost();
    }

private:
    size_t idx(int i, int j) const { return static_cast<size_t>(i) * n_ + j; }
    int at(int p) const { return tour_[(p % n_ + n_) % n_]; }
    int succ(int c) const { int p = pos_[c] + 1; return tour_[p == n_ ? 0 : p]; }
    int pred(int c) const { int p = pos_[c]; return tour_[p == 0 ? n_ - 1 : p - 1]; }
    // відстань по туру вперед від міста from до міста to
    int fwd(int from, int to) const { int d = pos_[to] - pos_[from]; return d < 0 ? d + n_ : d; }
    bool in_segment(int c, int first, int len) const { return fwd(first, c) < len; }

    int64_t delta_int(const Move& m) const {
        if (m.type == MoveType::TwoOpt) {
            const int sa = succ(m.a), sb = succ(m.b);
            return int64_t(dist(m.a, m.b)) + dist(sa, sb) - dist(m.a, sa) - dist(m.b, sb);
        }
        const int p = pred(m.a), nx = succ(m.b), v = succ(m.u);
        const int64_t removed = int64_t(dist(p, m.a)) + dist(m.b, nx) + dist(m.u, v);
        const int64_t added = int64_t(dist(p, nx)) +
                              (m.rev ? int64_t(dist(m.u, m.b)) + dist(m.a, v) : int64_t(dist(m.u, m.a)) + dist(m.b, v));
        return added - removed;
    }

    // Розвернути len позицій, починаючи з позиції start (циклічно).
    void reverse_positions(int start, int len) {
        int i = start, j = start + len - 1;
        if (j >= n_) j -= n_;
        for (int k = 0; k < len / 2; ++k) {
            std::swap(tour_[i], tour_[j]);
            pos_[tour_[i]] = i;
            pos_[tour_[j]] = j;
            if (++i == n_) i = 0;
            if (--j < 0) j = n_ - 1;
        }
    }

    void apply_two_opt(const Move& m) {
        // Розвернути шлях succ(a)..b або (рівносильно для циклу) succ(b)..a — коротший.
        const int sa = succ(m.a), sb = succ(m.b);
        const int len = fwd(sa, m.b) + 1;
        if (2 * len <= n_) reverse_positions(pos_[sa], len);
        else reverse_positions(pos_[sb], n_ - len);
    }

    void apply_or_opt(const Move& m) {
        // Тур: ... p [S = a..b] nx ... u v ... ; потрібно: ... p nx ... u [S або S^r] v ...
        // Міняємо місцями сусідні блоки за допомогою розворотів: або [S][nx..u],
        // або [v..p][S] — коротший із двох.
        const int L = m.len;
        const int nx = succ(m.b), v = succ(m.u);
        const int len_a = fwd(nx, m.u) + 1;  // довжина nx..u
        const int len_b = n_ - L - len_a;    // довжина v..p
        if (len_a <= len_b) {
            const int i = pos_[m.a];
            if (!m.rev) reverse_positions(i, L);
            reverse_positions((i + L) % n_, len_a);
            reverse_positions(i, L + len_a);
        } else {
            const int j = pos_[v];
            reverse_positions(j, len_b);
            if (!m.rev) reverse_positions((j + len_b) % n_, L);  // S ще на старому місці
            reverse_positions(j, len_b + L);
        }
    }

    int64_t compute_cost() const {
        int64_t c = 0;
        for (int i = 0; i + 1 < n_; ++i) c += dist(tour_[i], tour_[i + 1]);
        return c + dist(tour_[n_ - 1], tour_[0]);
    }

    void sync_pos() {
        for (int i = 0; i < n_; ++i) pos_[tour_[i]] = i;
    }

    void build_neighbors() {
        neigh_.resize(static_cast<size_t>(n_) * kNeighbors);
        std::vector<std::pair<int32_t, int>> cand(n_ - 1);
        for (int i = 0; i < n_; ++i) {
            int k = 0;
            for (int j = 0; j < n_; ++j)
                if (j != i) cand[k++] = {dist(i, j), j};
            std::partial_sort(cand.begin(), cand.begin() + kNeighbors, cand.end());
            for (int t = 0; t < kNeighbors; ++t) neigh_[i * kNeighbors + t] = cand[t].second;
        }
        double s = 0;
        for (int i = 0; i < n_; ++i) s += dist(i, neigh_[i * kNeighbors]);
        scale_ = std::max(1.0, s / n_);
    }

    int n_;
    std::string name_;
    std::vector<int32_t> dist_;
    std::vector<int> neigh_;
    std::vector<int> tour_, pos_;
    int64_t cost_ = 0;
    double scale_ = 1;
};

}  // namespace ls
