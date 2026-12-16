#pragma once
// Парсер TSPLIB (симетричний TSP із координатами) і функції відстаней
// за специфікацією TSPLIB 95 (G. Reinelt, 1995).
// Підтримувані EDGE_WEIGHT_TYPE: EUC_2D, CEIL_2D, ATT, GEO.
#include <cmath>
#include <cstdint>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace ls::tsp {

enum class Metric { Euc2D, Ceil2D, Att, Geo };

struct Instance {
    std::string name;
    Metric metric = Metric::Euc2D;
    std::vector<double> x, y;
    int n() const { return static_cast<int>(x.size()); }
};

namespace detail {
inline std::string trim(const std::string& s) {
    size_t a = s.find_first_not_of(" \t\r"), b = s.find_last_not_of(" \t\r");
    return a == std::string::npos ? "" : s.substr(a, b - a + 1);
}
// "KEY : VALUE", "KEY: VALUE", "KEY :VALUE" -> (KEY, VALUE)
inline bool split_header(const std::string& line, std::string& key, std::string& val) {
    auto c = line.find(':');
    if (c == std::string::npos) return false;
    key = trim(line.substr(0, c));
    val = trim(line.substr(c + 1));
    return true;
}
}  // namespace detail

inline Instance parse_tsplib(std::istream& in) {
    Instance inst;
    std::string line, key, val, type = "TSP", ewt;
    int dim = -1;
    bool coords = false;
    while (std::getline(in, line)) {
        std::string t = detail::trim(line);
        if (t.empty()) continue;
        if (t == "NODE_COORD_SECTION") { coords = true; break; }
        if (t == "EOF") break;
        if (!detail::split_header(t, key, val)) throw std::runtime_error("tsplib: bad header line: " + t);
        if (key == "NAME") inst.name = val;
        else if (key == "TYPE") type = val;
        else if (key == "DIMENSION") dim = std::stoi(val);
        else if (key == "EDGE_WEIGHT_TYPE") ewt = val;
    }
    if (type != "TSP") throw std::runtime_error("tsplib: unsupported TYPE " + type);
    if (ewt == "EUC_2D") inst.metric = Metric::Euc2D;
    else if (ewt == "CEIL_2D") inst.metric = Metric::Ceil2D;
    else if (ewt == "ATT") inst.metric = Metric::Att;
    else if (ewt == "GEO") inst.metric = Metric::Geo;
    else throw std::runtime_error("tsplib: unsupported EDGE_WEIGHT_TYPE '" + ewt + "'");
    if (!coords || dim <= 0) throw std::runtime_error("tsplib: missing DIMENSION or NODE_COORD_SECTION");

    inst.x.assign(dim, 0);
    inst.y.assign(dim, 0);
    std::vector<char> seen(dim, 0);
    for (int k = 0; k < dim; ++k) {
        int id;
        double x, y;
        if (!(in >> id >> x >> y)) throw std::runtime_error("tsplib: truncated NODE_COORD_SECTION");
        if (id < 1 || id > dim || seen[id - 1]) throw std::runtime_error("tsplib: bad node id " + std::to_string(id));
        seen[id - 1] = 1;
        inst.x[id - 1] = x;
        inst.y[id - 1] = y;
    }
    return inst;
}

inline Instance load_tsplib(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot open " + path);
    return parse_tsplib(f);
}

// Оптимальний тур у форматі TSPLIB (.opt.tour): міста 0-індексовані.
inline std::vector<int> load_tour(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::string line;
    while (std::getline(f, line) && detail::trim(line) != "TOUR_SECTION") {}
    std::vector<int> tour;
    long id;
    while (f >> id && id != -1) tour.push_back(static_cast<int>(id - 1));
    return tour;
}

// Відстань за специфікацією TSPLIB 95, розд. 2.
inline int32_t distance(const Instance& in, int i, int j) {
    const double dx = in.x[i] - in.x[j], dy = in.y[i] - in.y[j];
    switch (in.metric) {
        case Metric::Euc2D:
            return static_cast<int32_t>(std::sqrt(dx * dx + dy * dy) + 0.5);
        case Metric::Ceil2D:
            return static_cast<int32_t>(std::ceil(std::sqrt(dx * dx + dy * dy)));
        case Metric::Att: {
            const double r = std::sqrt((dx * dx + dy * dy) / 10.0);
            const int32_t t = static_cast<int32_t>(r + 0.5);
            return t < r ? t + 1 : t;
        }
        case Metric::Geo: {
            // Координати у форматі DDD.MM (градуси.хвилини). Ціла частина — відсіканням,
            // як у референсному коді TSPLIB (див. TSPLIB FAQ).
            const double PI = 3.141592, RRR = 6378.388;
            auto rad = [&](double v) {
                const double deg = static_cast<int>(v);
                return PI * (deg + 5.0 * (v - deg) / 3.0) / 180.0;
            };
            const double lat_i = rad(in.x[i]), lon_i = rad(in.y[i]);
            const double lat_j = rad(in.x[j]), lon_j = rad(in.y[j]);
            const double q1 = std::cos(lon_i - lon_j), q2 = std::cos(lat_i - lat_j), q3 = std::cos(lat_i + lat_j);
            return static_cast<int32_t>(RRR * std::acos(0.5 * ((1.0 + q1) * q2 - (1.0 - q1) * q3)) + 1.0);
        }
    }
    return 0;
}

}  // namespace ls::tsp
