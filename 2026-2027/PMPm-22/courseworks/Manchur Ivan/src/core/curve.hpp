#pragma once
// Крива збіжності: час -> найкраща вартість, дискретизована в лог-шкалі часу.
// Час ділиться на кошики по bins_per_decade на декаду, починаючи з t_min;
// у кожному кошику зберігається остання (найкраща) точка. Тож розмір кривої
// обмежений (~10 точок на декаду) незалежно від кількості покращень.
#include <cmath>
#include <vector>

namespace ls {

struct CurvePoint {
    double t;     // секунди від початку запуску
    double best;  // найкраща вартість на момент t
};

class Curve {
public:
    explicit Curve(double t_min = 1e-4, int bins_per_decade = 10)
        : t_min_(t_min), bpd_(bins_per_decade) {}

    // Викликати при кожному покращенні найкращого розв'язку.
    void record(double t, double best) {
        int b = bin(t);
        if (!pts_.empty() && bins_.back() == b) {
            pts_.back() = {t, best};
        } else {
            pts_.push_back({t, best});
            bins_.push_back(b);
        }
    }

    const std::vector<CurvePoint>& points() const { return pts_; }

private:
    int bin(double t) const {
        if (t <= t_min_) return 0;
        return 1 + static_cast<int>(std::floor(bpd_ * std::log10(t / t_min_)));
    }

    double t_min_;
    int bpd_;
    std::vector<CurvePoint> pts_;
    std::vector<int> bins_;
};

}  // namespace ls
