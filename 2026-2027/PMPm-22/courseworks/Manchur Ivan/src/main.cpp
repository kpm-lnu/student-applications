// CLI солвера.
//   lsearch --problem toy --instance 1000 --algo descent --time 1 --seed 0
//           [--params "k=v,..."] [--out run.json] [--solution sol.txt]
// Результат — один JSON-рядок (у файл --out або в stdout).
// Коди виходу: 0 — успіх, 1 — помилка під час запуску, 2 — неправильні аргументи.
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <string>

#include "algorithms/registry.hpp"
#include "core/report.hpp"
#include "core/runner.hpp"
#include "problems/ahc001/ahc001.hpp"
#include "problems/ahc006/ahc006.hpp"
#include "problems/ahc032/ahc032.hpp"
#include "problems/ahc041/ahc041.hpp"
#include "problems/toy/toy_perm.hpp"
#include "problems/tsp/tsp.hpp"

namespace {

const char* kUsage =
    "usage: lsearch --problem P --instance I --algo A --time SEC --seed S\n"
    "               [--params \"k=v,...\"] [--out FILE.json] [--solution FILE]\n"
    "problems: tsp (instance = path to .tsp), ahc001, ahc006, ahc032, ahc041 (instance = path to input),\n"
    "          toy (instance = n)\n";

std::string algos_list() {
    std::string s;
    for (auto& a : ls::algorithm_names()) s += (s.empty() ? "" : ", ") + a;
    return s;
}

ls::RunReport dispatch(const ls::RunConfig& cfg, std::ostream* sol) {
    if (cfg.problem == "toy") return ls::run_once<ls::ToyPerm>(cfg, sol);
    if (cfg.problem == "tsp") return ls::run_once<ls::Tsp>(cfg, sol);
    if (cfg.problem == "ahc001") return ls::run_once<ls::Ahc001>(cfg, sol);
    if (cfg.problem == "ahc006") return ls::run_once<ls::Ahc006>(cfg, sol);
    if (cfg.problem == "ahc032") return ls::run_once<ls::Ahc032>(cfg, sol);
    if (cfg.problem == "ahc041") return ls::run_once<ls::Ahc041>(cfg, sol);
    throw std::invalid_argument("unknown problem: " + cfg.problem);
}

}  // namespace

int main(int argc, char** argv) {
    std::map<std::string, std::string> args;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "-h" || a == "--help") {
            std::cout << kUsage << "algorithms: " << algos_list() << "\n";
            return 0;
        }
        if (a.rfind("--", 0) != 0 || i + 1 >= argc) {
            std::cerr << "bad argument: " << a << "\n" << kUsage;
            return 2;
        }
        args[a.substr(2)] = argv[++i];
    }

    ls::RunConfig cfg;
    try {
        for (auto& kv : args) {
            const auto& k = kv.first;
            const auto& v = kv.second;
            if (k == "problem") cfg.problem = v;
            else if (k == "instance") cfg.instance = v;
            else if (k == "algo") cfg.algo = v;
            else if (k == "params") cfg.params = v;
            else if (k == "time") cfg.time = std::stod(v);
            else if (k == "seed") cfg.seed = std::stoull(v);
            else if (k != "out" && k != "solution") throw std::invalid_argument("unknown option --" + k);
        }
        if (cfg.problem.empty() || cfg.instance.empty() || cfg.algo.empty())
            throw std::invalid_argument("--problem, --instance and --algo are required");
        if (!(cfg.time > 0)) throw std::invalid_argument("--time must be > 0");
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n" << kUsage;
        return 2;
    }

    try {
        std::unique_ptr<std::ofstream> sol;
        if (args.count("solution")) {
            sol = std::make_unique<std::ofstream>(args["solution"]);
            if (!*sol) throw std::runtime_error("cannot open " + args["solution"]);
        }
        ls::RunReport r = dispatch(cfg, sol.get());

        if (args.count("out")) {
            std::ofstream out(args["out"]);
            if (!out) throw std::runtime_error("cannot open " + args["out"]);
            ls::write_json(out, r);
        } else {
            ls::write_json(std::cout, r);
        }
        if (!r.valid) {
            std::cerr << "error: final solution is invalid\n";
            return 1;
        }
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
