# ECM on N before NFS (ecm_gpu) and ECPP certificates of the factors
# (ecpp_prove), with gmp-ecpp-cuda's libgmpecmfft and libgmpecpp. Both
# libraries are GPL-3.0-or-later, so these two programs are too (the
# rest of cado-nfs does not link them). See README.md here.
#
# Looked up in $GMPECPP_HOME/{include,lib64,lib}, then the usual places
# (/usr/local). ecpp_prove needs only libgmpecpp; ecm_gpu needs
# libgmpecmfft and CUDA as well.

find_path(GMPECPP_INCLUDE_DIR gmpecpp.h
    HINTS ENV GMPECPP_HOME PATH_SUFFIXES include
    PATHS /usr/local/include)
find_library(GMPECPP_LIBRARY gmpecpp
    HINTS ENV GMPECPP_HOME PATH_SUFFIXES lib64 lib
    PATHS /usr/local/lib64 /usr/local/lib)
find_path(GMPECMFFT_INCLUDE_DIR gmpecmfft.h
    HINTS ENV GMPECPP_HOME PATH_SUFFIXES include
    PATHS /usr/local/include)
find_library(GMPECMFFT_LIBRARY gmpecmfft
    HINTS ENV GMPECPP_HOME PATH_SUFFIXES lib64 lib
    PATHS /usr/local/lib64 /usr/local/lib)

if(NOT GMPECPP_INCLUDE_DIR OR NOT GMPECPP_LIBRARY)
    message(STATUS "libgmpecpp not found; no ECM/ECPP stage"
        " (set GMPECPP_HOME)")
    return()
endif()

# The libraries are usually in /usr/local/lib64, which the dynamic
# linker may not search: keep their directory in the installed rpath.
get_filename_component(gmpecpp_libdir ${GMPECPP_LIBRARY} DIRECTORY)

add_executable(ecpp_prove ecpp_prove.cpp)
target_include_directories(ecpp_prove PRIVATE ${GMPECPP_INCLUDE_DIR})
target_link_libraries(ecpp_prove PRIVATE ${GMPECPP_LIBRARY} ${gmp_libname})
set_target_properties(ecpp_prove PROPERTIES
    INSTALL_RPATH "${gmpecpp_libdir}" INSTALL_RPATH_USE_LINK_PATH ON)
install(TARGETS ecpp_prove RUNTIME DESTINATION ${LIBSUFFIX}/gmpecpp)
message(STATUS "gmp-ecpp: ECPP certificates (${GMPECPP_LIBRARY})")

if(HAVE_CUDA AND GMPECMFFT_INCLUDE_DIR AND GMPECMFFT_LIBRARY)
    get_filename_component(gmpecmfft_libdir ${GMPECMFFT_LIBRARY} DIRECTORY)
    add_executable(ecm_gpu ecm_gpu.cpp)
    target_include_directories(ecm_gpu PRIVATE ${GMPECMFFT_INCLUDE_DIR})
    target_link_libraries(ecm_gpu PRIVATE ${GMPECMFFT_LIBRARY}
        ${GMPECPP_LIBRARY} CUDA::cudart ${gmp_libname})
    mark_targets_as_openmp(ecm_gpu)
    # curves spread over the nodes of an MPI job, in an MPI build
    mark_targets_as_mpi(ecm_gpu)
    set_target_properties(ecm_gpu PROPERTIES
        INSTALL_RPATH "${gmpecmfft_libdir};${gmpecpp_libdir}"
        INSTALL_RPATH_USE_LINK_PATH ON)
    install(TARGETS ecm_gpu RUNTIME DESTINATION ${LIBSUFFIX}/gmpecpp)
    if(WITH_MPI)
        message(STATUS "gmp-ecpp: GPU ECM, MPI (${GMPECMFFT_LIBRARY})")
    else()
        message(STATUS "gmp-ecpp: GPU ECM (${GMPECMFFT_LIBRARY})")
    endif()
else()
    message(STATUS "gmp-ecpp: no GPU ECM (needs CUDA and libgmpecmfft)")
endif()
