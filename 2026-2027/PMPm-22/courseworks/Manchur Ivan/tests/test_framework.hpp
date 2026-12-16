#pragma once
// Мінімальний тестовий фреймворк без зовнішніх залежностей.
// TEST(name) { ... REQUIRE(cond); ... }  — тести реєструються автоматично.
// Запуск: ./tests [фільтр-підрядок]
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace ls::test {

struct Failure : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct Case {
    std::string name;
    std::function<void()> fn;
};

inline std::vector<Case>& registry() {
    static std::vector<Case> r;
    return r;
}

struct Registrar {
    Registrar(const char* name, std::function<void()> fn) { registry().push_back({name, std::move(fn)}); }
};

inline int run_all(const std::string& filter) {
    int failed = 0, ran = 0;
    for (auto& c : registry()) {
        if (!filter.empty() && c.name.find(filter) == std::string::npos) continue;
        ++ran;
        try {
            c.fn();
            std::cout << "[ OK ] " << c.name << "\n";
        } catch (const std::exception& e) {
            ++failed;
            std::cout << "[FAIL] " << c.name << ": " << e.what() << "\n";
        }
    }
    std::cout << ran - failed << "/" << ran << " passed\n";
    return failed == 0 && ran > 0 ? 0 : 1;
}

}  // namespace ls::test

#define LS_CAT2(a, b) a##b
#define LS_CAT(a, b) LS_CAT2(a, b)
#define TEST(name)                                                              \
    static void LS_CAT(test_fn_, name)();                                       \
    static ls::test::Registrar LS_CAT(test_reg_, name)(#name, LS_CAT(test_fn_, name)); \
    static void LS_CAT(test_fn_, name)()

#define REQUIRE_MSG(cond, msg)                                                                     \
    do {                                                                                           \
        if (!(cond))                                                                               \
            throw ls::test::Failure(std::string(__FILE__) + ":" + std::to_string(__LINE__) + ": " + \
                                    #cond + " -- " + std::string(msg));                            \
    } while (0)

#define REQUIRE(cond) REQUIRE_MSG(cond, "")
