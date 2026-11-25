add_custom_target(benchmarks)

add_library(bench_harness
    harness.cpp
    benchmark.cpp
    bench_params.cpp)
target_link_libraries(bench_harness)

function(add_bench_executable)
    add_executable(${ARGV})
    add_dependencies(benchmarks ${ARGV0})
    file(RELATIVE_PATH relpath ${CMAKE_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR})
    install(TARGETS ${ARGV0} DESTINATION ${LIBSUFFIX}/${relpath})
endfunction()

function(add_benchfile)
    configure_file(${ARGV0} benchlist.csv COPYONLY)
    file(RELATIVE_PATH relpath ${CMAKE_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR})
    install(FILES ${ARGV0} DESTINATION ${LIBSUFFIX}/${relpath})
endfunction()

function(add_benchscript)
    configure_file(${ARGV0} ${ARGV0} COPYONLY)
    file(RELATIVE_PATH relpath ${CMAKE_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR})
    install(PROGRAMS ${ARGV0} DESTINATION ${LIBSUFFIX}/${relpath})
endfunction()

add_benchscript(guards.sh)

include_directories(.)

add_subdirectory(polyselect)
add_subdirectory(utils)
add_subdirectory(rsa240)

add_benchfile(benchlist.csv)

# We know that ${BINSUFFIX} already holds these scripts, because our install
# target is excluded from all (and it is expected that cmake --install benches
# is called after the default cmake --install)
install(CODE "
    file(CREATE_LINK ${CMAKE_INSTALL_PREFIX}/${BINSUFFIX}/cado-nfs.py
         ${CMAKE_INSTALL_PREFIX}/${LIBSUFFIX}/cado-nfs.py SYMBOLIC)
    file(CREATE_LINK ${CMAKE_INSTALL_PREFIX}/${BINSUFFIX}/cado-nfs-client.py
        ${CMAKE_INSTALL_PREFIX}/${LIBSUFFIX}/cado-nfs-client.py SYMBOLIC)
")
