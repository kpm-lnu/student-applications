#pragma once
// Інтерфейс задачі та контекст запуску алгоритму.
//
// Задача — це клас P (статичний поліморфізм: алгоритми є шаблонами над P, тож
// виклики delta/apply інлайнуються). Усі задачі МІНІМІЗУЮТЬ cost(); якщо
// оригінальна метрика максимізується (score AHC), cost = -score, а objective()
// повертає метрику в оригінальному вигляді для звітів.
//
// Вимоги до P:
//   explicit P(const std::string& instance);   // завантажити екземпляр
//   using Move = ...;                           // опис ходу (дешевий для копіювання)
//   using Snapshot = ...;                       // копія розв'язку (для збереження найкращого)
//
//   void   init(Rng& rng);                      // початковий розв'язок (детермінований за rng)
//   double cost() const;                        // поточна вартість (підтримується інкрементно)
//   double full_cost() const;                   // вартість, перерахована з нуля (для перевірок)
//   Move   random_move(Rng& rng) const;         // випадковий хід із функції сусідства
//   double delta(const Move& m) const;          // cost після apply(m) мінус cost до
//   void   apply(const Move& m);                // застосувати хід, оновити cost()
//   Snapshot snapshot() const;
//   void   restore(const Snapshot& s);
//   bool   valid() const;                       // розв'язок допустимий
//   double objective() const;                   // метрика для звіту (довжина туру, score AHC)
//   void   write_solution(std::ostream&) const; // формат, який приймає оцінювач
//   double scale() const;                       // НЕОБОВ'ЯЗКОВО: одиниця вимірювання параметрів
//                                               // алгоритмів (T0, поріг, рівень) у одиницях cost;
//                                               // якщо немає — 1 (параметри абсолютні)
//
// Контракт алгоритму:
//   template <class P> AlgoStats algo(P& p, Context& ctx);
//   На вході p містить початковий розв'язок; на виході p містить НАЙКРАЩИЙ
//   знайдений розв'язок. Алгоритм викликає ctx.improved(best) при кожному
//   покращенні найкращого і зупиняється, коли ctx.budget.running() == false.
#include <cstdint>

#include "core/curve.hpp"
#include "core/params.hpp"
#include "core/rng.hpp"
#include "core/timer.hpp"

namespace ls {

struct Context {
    Rng& rng;            // потік випадкових чисел пошуку (окремий від потоку init)
    TimeBudget& budget;  // контроль часу
    Curve& curve;        // крива збіжності
    Params& params;      // параметри алгоритму

    void improved(double best) { curve.record(budget.elapsed(), best); }
};

// Масштаб параметрів задачі: P::scale(), якщо визначено, інакше 1.
template <class P>
auto problem_scale(const P& p, int) -> decltype(p.scale()) { return p.scale(); }
template <class P>
double problem_scale(const P&, long) { return 1.0; }
template <class P>
double problem_scale(const P& p) { return problem_scale(p, 0); }

struct AlgoStats {
    uint64_t iterations = 0;  // кількість оцінених ходів
    uint64_t accepted = 0;    // кількість прийнятих ходів
    uint64_t restarts = 0;    // для алгоритмів із перезапусками
};

}  // namespace ls
