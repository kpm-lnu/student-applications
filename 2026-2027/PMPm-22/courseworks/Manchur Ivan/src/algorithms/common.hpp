#pragma once
// Спільна інфраструктура алгоритмів.
//
// BestTracker — зберігає найкращий розв'язок «ліниво»: копія знімається лише
// тоді, коли поточний розв'язок є найкращим і пошук от-от піде з нього в гірший
// стан. Так копіювання (O(n)) не відбувається на кожному покращенні.
//
// acceptance_search — єдиний цикл пошуку для алгоритмів, що відрізняються лише
// правилом прийняття ходу (SA, TA, LAHC, GD). Усі вони використовують однакові
// генерацію ходу, дельту, контроль часу й облік найкращого — тож порівнюються
// саме правила прийняття.
//
// Правило прийняття (Acceptor) має методи:
//   void schedule(double frac);                   // оновити розклад (frac = t/T), викликається при зміні frac
//   bool accept(double d, double cur, Rng& rng);  // d > 0: чи прийняти погіршення (d <= 0 приймається завжди)
//   void after(double cur);                       // після кроку (прийнятого чи ні); cur — поточна вартість
#include "core/problem.hpp"

namespace ls {

template <class P>
class BestTracker {
public:
    BestTracker(P& p, Context& ctx) : p_(p), ctx_(ctx), best_(p.cost()) {}

    // Викликати перед зміною поточного розв'язку, що може його погіршити.
    void before_change(double d) {
        if (cur_is_best_ && d > 0) {
            snap_ = p_.snapshot();
            cur_is_best_ = false;
        }
    }
    // Перед зміною з невідомою дельтою (наприклад, перезапуск).
    void before_unknown_change() { before_change(1.0); }

    // Викликати після зміни поточного розв'язку.
    void after_change() {
        const double c = p_.cost();
        if (c < best_) {
            best_ = c;
            cur_is_best_ = true;
            ctx_.improved(best_);
        }
    }

    // Наприкінці: повернути в p найкращий розв'язок.
    void finish() {
        if (!cur_is_best_) p_.restore(snap_);
    }

    double best() const { return best_; }

private:
    P& p_;
    Context& ctx_;
    double best_;
    bool cur_is_best_ = true;
    typename P::Snapshot snap_;
};

template <class P, class Acceptor>
AlgoStats acceptance_search(P& p, Context& ctx, Acceptor& acc) {
    AlgoStats st;
    BestTracker<P> best(p, ctx);
    double last_frac = -1;
    while (ctx.budget.running()) {
        if (ctx.budget.frac() != last_frac) {
            last_frac = ctx.budget.frac();
            acc.schedule(last_frac);
        }
        const auto m = p.random_move(ctx.rng);
        const double d = p.delta(m);
        ++st.iterations;
        if (d <= 0 || acc.accept(d, p.cost(), ctx.rng)) {
            best.before_change(d);
            p.apply(m);
            ++st.accepted;
            if (d < 0) best.after_change();
        }
        acc.after(p.cost());
    }
    best.finish();
    return st;
}

}  // namespace ls
