include_directories(${PROJECT_SOURCE_DIR}/polyselect)


add_bench_executable(lognorm lognorm.cpp)
target_link_libraries(lognorm PUBLIC bench_harness polyselect_common)

add_benchfile(benchlist.csv)
