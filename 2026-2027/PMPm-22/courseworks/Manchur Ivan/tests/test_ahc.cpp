// Тести задач AHC: дельта проти повного перерахунку, snapshot/restore,
// допустимість після багатьох ходів. Відповідність офіційному оцінювачу —
// окремо, tests/check_ahc_official.py (ctest: ahc_official_*).
#include "check_problem.hpp"
#include "problems/ahc001/ahc001.hpp"
#include "problems/ahc006/ahc006.hpp"
#include "problems/ahc032/ahc032.hpp"
#include "problems/ahc041/ahc041.hpp"
#include "test_framework.hpp"

using namespace ls;

namespace {
const std::string kAhc = LS_DATA_DIR "/ahc/";

template <class P>
void check_problem(const std::string& id, int moves) {
    for (const char* f : {"in/0000.txt", "in/0007.txt", "tune/1000.txt"}) {
        P p(kAhc + id + "/" + f);
        Rng rng(11);
        p.init(rng);
        REQUIRE_MSG(p.valid(), id + " " + f + ": initial solution invalid");
        test::check_delta(p, rng, moves);
        test::check_snapshot(p, rng, moves / 10);
    }
}
}  // namespace

TEST(ahc001_delta_snapshot) { check_problem<Ahc001>("ahc001", 20000); }
TEST(ahc006_delta_snapshot) { check_problem<Ahc006>("ahc006", 20000); }
TEST(ahc032_delta_snapshot) { check_problem<Ahc032>("ahc032", 20000); }
TEST(ahc041_delta_snapshot) { check_problem<Ahc041>("ahc041", 20000); }

TEST(ahc001_moves_keep_rectangles_disjoint) {
    Ahc001 p(kAhc + "ahc001/in/0003.txt");
    Rng rng(1);
    p.init(rng);
    for (int k = 0; k < 50000; ++k) {
        p.apply(p.random_move(rng));
        if (k % 5000 == 0) REQUIRE(p.valid());
    }
    REQUIRE(p.valid());
}

TEST(ahc006_init_is_random_and_valid) {
    Ahc006 a(kAhc + "ahc006/in/0000.txt"), b(kAhc + "ahc006/in/0000.txt");
    Rng r1(1), r2(2);
    a.init(r1);
    b.init(r2);
    REQUIRE(a.valid() && b.valid());
    REQUIRE(a.route() != b.route());
}

TEST(ahc041_height_limit_respected) {
    Ahc041 p(kAhc + "ahc041/in/0001.txt");
    Rng rng(3);
    p.init(rng);
    for (int k = 0; k < 200000; ++k) p.apply(p.random_move(rng));
    REQUIRE(p.valid());  // valid() перевіряє висоту ≤ H, ребра з G, ациклічність
    REQUIRE(p.objective() > 1);
}
