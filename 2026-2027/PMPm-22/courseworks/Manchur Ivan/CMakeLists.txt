cmake_minimum_required(VERSION 3.16)
project(local_search LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Прапорці фіксуються в метаданих кожного запуску (див. src/core/report.hpp).
set(CMAKE_CXX_FLAGS_RELEASE "-O2 -DNDEBUG")
option(LS_NATIVE "Compile with -march=native" ON)

add_library(ls_common INTERFACE)
target_include_directories(ls_common INTERFACE ${CMAKE_SOURCE_DIR}/src)
target_compile_options(ls_common INTERFACE -Wall -Wextra -Wpedantic)
if(LS_NATIVE)
  target_compile_options(ls_common INTERFACE -march=native)
  set(LS_ARCH_FLAG " -march=native")
endif()
string(TOUPPER "${CMAKE_BUILD_TYPE}" LS_BT)
target_compile_definitions(ls_common INTERFACE
  LS_BUILD_FLAGS="${CMAKE_BUILD_TYPE}: ${CMAKE_CXX_FLAGS_${LS_BT}}${LS_ARCH_FLAG} -std=c++17")

add_executable(lsearch src/main.cpp)
target_link_libraries(lsearch PRIVATE ls_common)

enable_testing()
add_executable(unit_tests tests/test_main.cpp tests/test_core.cpp tests/test_toy.cpp tests/test_tsp.cpp tests/test_ahc.cpp tests/test_algorithms.cpp)
target_link_libraries(unit_tests PRIVATE ls_common)
target_include_directories(unit_tests PRIVATE ${CMAKE_SOURCE_DIR}/tests)
target_compile_definitions(unit_tests PRIVATE LS_DATA_DIR="${CMAKE_SOURCE_DIR}/data")
add_test(NAME unit_tests COMMAND unit_tests)
add_test(NAME cli_smoke COMMAND lsearch --problem toy --instance 300 --algo descent --time 0.1 --seed 0)
add_test(NAME cli_bad_args COMMAND lsearch --problem toy)
set_tests_properties(cli_bad_args PROPERTIES WILL_FAIL TRUE)
add_test(NAME cli_tsp_smoke COMMAND lsearch --problem tsp --instance ${CMAKE_SOURCE_DIR}/data/tsplib/eil51.tsp --algo descent --time 0.1 --seed 0)

# Звірка з офіційними оцінювачами AtCoder (потрібні зібрані tools, див. data/ahc/generate.sh)
find_package(Python3 COMPONENTS Interpreter)
if(Python3_FOUND)
  foreach(id ahc001 ahc006 ahc032 ahc041)
    add_test(NAME ahc_official_${id}
             COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/check_ahc_official.py $<TARGET_FILE:lsearch> ${id} --time 0.05)
  endforeach()
endif()

add_executable(delta_probe src/tools/delta_probe.cpp)
target_link_libraries(delta_probe PRIVATE ls_common)
