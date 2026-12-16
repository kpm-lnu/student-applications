#pragma once
// Параметри алгоритму у вигляді "key=value,key2=value2".
// Кожен прочитаний ключ позначається як використаний; невикористані ключі після
// запуску — помилка (ловить описки в конфігах, які інакше мовчки ігнорувалися б).
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace ls {

class Params {
public:
    Params() = default;
    explicit Params(const std::string& spec) {
        std::stringstream ss(spec);
        std::string item;
        while (std::getline(ss, item, ',')) {
            item = trim(item);
            if (item.empty()) continue;
            auto eq = item.find('=');
            if (eq == std::string::npos)
                throw std::invalid_argument("bad parameter (expected key=value): " + item);
            std::string key = trim(item.substr(0, eq));
            std::string val = trim(item.substr(eq + 1));
            if (key.empty()) throw std::invalid_argument("empty parameter name: " + item);
            if (values_.count(key)) throw std::invalid_argument("duplicate parameter: " + key);
            values_[key] = val;
        }
    }

    bool has(const std::string& key) const { return values_.count(key) > 0; }

    double get_double(const std::string& key, double def) {
        auto it = find(key);
        if (it == values_.end()) return def;
        size_t pos = 0;
        double v = std::stod(it->second, &pos);
        if (pos != it->second.size()) throw std::invalid_argument("not a number: " + key + "=" + it->second);
        return v;
    }

    long long get_int(const std::string& key, long long def) {
        auto it = find(key);
        if (it == values_.end()) return def;
        size_t pos = 0;
        long long v = std::stoll(it->second, &pos);
        if (pos != it->second.size()) throw std::invalid_argument("not an integer: " + key + "=" + it->second);
        return v;
    }

    // Обов'язковий параметр: помилка, якщо не задано (немає «тихих» значень за замовчуванням).
    double require_double(const std::string& key) {
        if (!has(key)) throw std::invalid_argument("missing required parameter: " + key);
        return get_double(key, 0);
    }
    long long require_int(const std::string& key) {
        if (!has(key)) throw std::invalid_argument("missing required parameter: " + key);
        return get_int(key, 0);
    }

    std::string get_string(const std::string& key, const std::string& def) {
        auto it = find(key);
        return it == values_.end() ? def : it->second;
    }

    std::vector<std::string> unused() const {
        std::vector<std::string> r;
        for (auto& kv : values_)
            if (!used_.count(kv.first)) r.push_back(kv.first);
        return r;
    }

    // Нормалізоване подання (відсортовані ключі) — для логів.
    std::string to_string() const {
        std::string s;
        for (auto& kv : values_) {
            if (!s.empty()) s += ',';
            s += kv.first + "=" + kv.second;
        }
        return s;
    }

private:
    std::map<std::string, std::string>::const_iterator find(const std::string& key) {
        auto it = values_.find(key);
        if (it != values_.end()) used_[key] = true;
        return it;
    }
    static std::string trim(const std::string& s) {
        size_t a = s.find_first_not_of(" \t"), b = s.find_last_not_of(" \t");
        return a == std::string::npos ? "" : s.substr(a, b - a + 1);
    }

    std::map<std::string, std::string> values_;
    std::map<std::string, bool> used_;
};

}  // namespace ls
