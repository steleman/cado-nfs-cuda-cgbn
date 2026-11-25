#include_directories(${PROJECT_SOURCE_DIR}/utils/arith)

add_bench_executable(arith
    arith.cpp
    bench_arith_ul.cpp
    bench_arith_15ul.cpp
    bench_arith_2ul2.cpp
    bench_arith_mpz.cpp)

target_link_libraries(arith PUBLIC bench_harness utils)

add_benchfile(benchlist.csv)
