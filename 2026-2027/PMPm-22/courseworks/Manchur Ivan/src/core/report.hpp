#pragma once
// Результат одного запуску у форматі JSON (один об'єкт на рядок).
// Кожен запуск пише окремий файл, тож паралельні запуски не конфліктують;
// experiments/run.py збирає їх у підсумковий CSV.
#include <cmath>
#include <cstdio>
#include <fstream>
#include <ostream>
#include <string>
#include <vector>

#include "core/curve.hpp"
#include "core/problem.hpp"

#ifndef LS_BUILD_FLAGS
#define LS_BUILD_FLAGS "unknown"
#endif

namespace ls {

struct RunReport {
    std::string problem, instance, algo, params;
    double time_budget = 0;
    uint64_t seed = 0;
    double init_cost = 0, final_cost = 0, objective = 0;
    double elapsed = 0;
    bool valid = false;
    AlgoStats stats;
    std::vector<CurvePoint> curve;
};

inline std::string json_escape(const std::string& s) {
    std::string r;
    for (char c : s) {
        switch (c) {
            case '"': r += "\\\""; break;
            case '\\': r += "\\\\"; break;
            case '\n': r += "\\n"; break;
            case '\t': r += "\\t"; break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof buf, "\\u%04x", c);
                    r += buf;
                } else {
                    r += c;
                }
        }
    }
    return r;
}

inline std::string json_num(double x) {
    if (!std::isfinite(x)) return "null";
    char buf[32];
    std::snprintf(buf, sizeof buf, "%.17g", x);
    return buf;
}

inline std::string cpu_model() {
    std::ifstream f("/proc/cpuinfo");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("model name", 0) == 0) {
            auto p = line.find(':');
            if (p != std::string::npos) return line.substr(p + 2);
        }
    }
    return "unknown";
}

inline void write_json(std::ostream& os, const RunReport& r) {
    auto str = [](const std::string& s) { return "\"" + json_escape(s) + "\""; };
    os << "{"
       << "\"problem\":" << str(r.problem) << ","
       << "\"instance\":" << str(r.instance) << ","
       << "\"algo\":" << str(r.algo) << ","
       << "\"params\":" << str(r.params) << ","
       << "\"time_budget\":" << json_num(r.time_budget) << ","
       << "\"seed\":" << r.seed << ","
       << "\"init_cost\":" << json_num(r.init_cost) << ","
       << "\"final_cost\":" << json_num(r.final_cost) << ","
       << "\"objective\":" << json_num(r.objective) << ","
       << "\"iterations\":" << r.stats.iterations << ","
       << "\"accepted\":" << r.stats.accepted << ","
       << "\"restarts\":" << r.stats.restarts << ","
       << "\"elapsed\":" << json_num(r.elapsed) << ","
       << "\"valid\":" << (r.valid ? "true" : "false") << ","
       << "\"curve\":[";
    for (size_t i = 0; i < r.curve.size(); ++i) {
        if (i) os << ",";
        os << "[" << json_num(r.curve[i].t) << "," << json_num(r.curve[i].best) << "]";
    }
    os << "],"
       << "\"meta\":{"
       << "\"compiler\":" << str(__VERSION__) << ","
       << "\"flags\":" << str(LS_BUILD_FLAGS) << ","
       << "\"cpu\":" << str(cpu_model()) << "}"
       << "}\n";
}

}  // namespace ls
