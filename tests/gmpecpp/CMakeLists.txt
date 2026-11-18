# The gmp-ecpp stage (gmpecpp/README.md): only when its programs are
# built. The GPU tests are skipped (exit 77) on a machine without a GPU.

if(TARGET ecpp_prove)
    cado_define_test(test_gmpecpp_ecpp
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-gmpecpp.sh
            ecpp ${CADO_NFS_SOURCE_DIR} $<TARGET_FILE:ecpp_prove>
        PROVIDE_TEMPORARY_WDIR
        TARGET_DEPENDENCIES ecpp_prove
        TIMEOUT 120)
endif()

cado_define_test(test_gmpecpp_split
    SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-gmpecpp.sh
        split ${CADO_NFS_SOURCE_DIR}
    PROVIDE_TEMPORARY_WDIR
    TIMEOUT 60)

if(TARGET ecm_gpu)
    cado_define_test(test_gmpecpp_ecm
        SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-gmpecpp.sh
            ecm $<TARGET_FILE:ecm_gpu>
        PROVIDE_TEMPORARY_WDIR
        TARGET_DEPENDENCIES ecm_gpu
        TIMEOUT 120)
    set_tests_properties(test_gmpecpp_ecm PROPERTIES SKIP_RETURN_CODE 77)

    if(TARGET ecpp_prove AND NOT HAVE_MPI)
        cado_define_test(test_gmpecpp_pipeline
            SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/test-gmpecpp.sh
                pipeline ${CADO_NFS_BINARY_DIR}/cado-nfs.py
            PROVIDE_TEMPORARY_WDIR
            TARGET_DEPENDENCIES ecm_gpu ecpp_prove
            TIMEOUT 300)
        set_tests_properties(test_gmpecpp_pipeline PROPERTIES
            SKIP_RETURN_CODE 77)
    endif()
endif()
