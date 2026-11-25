include_directories(${PROJECT_SOURCE_DIR}/utils/arithxx)

add_bench_executable(arithxx arithxx.cpp)
target_link_libraries(arithxx PUBLIC bench_harness utils)

add_benchfile(benchlist.csv)
