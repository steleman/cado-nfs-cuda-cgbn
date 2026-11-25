include_directories(${PROJECT_SOURCE_DIR}/utils)

add_bench_executable(double_poly_roots double_poly_roots.cpp)
target_link_libraries(double_poly_roots PUBLIC bench_harness utils)

add_subdirectory(arith)
add_subdirectory(arithxx)

add_benchfile(benchlist.csv)
