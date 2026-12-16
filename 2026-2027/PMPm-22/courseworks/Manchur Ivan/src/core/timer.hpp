#pragma once
// Контроль часу. Бюджет задано в секундах; розклади алгоритмів (температура,
// поріг, рівень) залежать від частки використаного часу frac() = t / T.
#include <chrono>
#include <cstdint>

namespace ls {

class Timer {
public:
    Timer() : start_(Clock::now()) {}
    void reset() { start_ = Clock::now(); }
    double elapsed() const {
        return std::chrono::duration<double>(Clock::now() - start_).count();
    }

private:
    using Clock = std::chrono::steady_clock;
    Clock::time_point start_;
};

// Годинник викликається не на кожній ітерації, а раз на check_every ітерацій
// (степінь двійки); між перевірками використовуються кешовані значення.
class TimeBudget {
public:
    explicit TimeBudget(double seconds, uint32_t check_every = 64)
        : limit_(seconds), mask_(round_pow2(check_every) - 1) {
        refresh();
    }

    // Викликати раз на ітерацію: true, поки час не вичерпано.
    bool running() {
        if ((++counter_ & mask_) == 0) refresh();
        return !expired_;
    }

    // Примусово оновити кеш і повернути актуальний час.
    double now() {
        refresh();
        return elapsed_;
    }

    double elapsed() const { return elapsed_; }  // кешоване значення
    double frac() const { return frac_; }        // кешоване, у [0, 1]
    double limit() const { return limit_; }
    bool expired() const { return expired_; }

private:
    void refresh() {
        elapsed_ = timer_.elapsed();
        expired_ = elapsed_ >= limit_;
        frac_ = limit_ > 0 ? (expired_ ? 1.0 : elapsed_ / limit_) : 1.0;
    }
    static uint32_t round_pow2(uint32_t x) {
        uint32_t p = 1;
        while (p < x) p <<= 1;
        return p;
    }

    Timer timer_;
    double limit_;
    uint32_t mask_;
    uint32_t counter_ = 0;
    double elapsed_ = 0, frac_ = 0;
    bool expired_ = false;
};

}  // namespace ls
