# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

cmake_minimum_required(VERSION 3.16)

set(SOLVER_BIDIAGONAL_OPS sgebrd cgebrd sorgbr cungbr sgesvda_strided_batched cgesvda_strided_batched)
set(SOLVER_COMPLEX_QR_OPS cgeqrf cungqr cunmqr ccgels ccgesv)
# The complex QR package runner links these four ABI sets together; CCgesv is not part of it.
set(SOLVER_COMPLEX_QR_RUNNER_OPS cgeqrf cungqr cunmqr ccgels)
set(SOLVER_CATLASS_OPS cholesky cpotrf sgeqrf sorgqr sormqr sgels xlarft)
set(SOLVER_JACOBI_INFO_OPS syevj syevj_batched sygvj)
if("arch35" IN_LIST SOC_ARCH_DIRS)
    list(APPEND SOLVER_JACOBI_INFO_OPS cheevj)
endif()
set(SOLVER_GESVDJ_INFO_OPS sgesvdj cgesvdj sgesvdj_batched cgesvdj_batched)

# Suites can select multiple directories. Keep library dependencies separate
# from the extra operators needed only to link the requested tests.
function(solver_select_dirs out)
    set(complex_cholesky cpotrf cpotrs cpotri cpotrf_batched cpotrs_batched)

    # Direct dependencies. The queue below resolves transitive and cyclic edges.
    set(deps_gebrd ${SOLVER_BIDIAGONAL_OPS})
    # Reconstruction tests generate both factors from the corresponding reduction.
    set(test_deps_sgebrd sorgbr)
    set(test_deps_sorgbr sgebrd)
    set(test_deps_cgebrd cungbr)
    set(test_deps_cungbr cgebrd)
    set(deps_sgetri sgetrf)
    set(deps_sgetri_batched sgetri)
    set(deps_smatinv_batched sgetri)
    set(deps_cgetri_batched cgetri)
    set(deps_sgels sgeqrf sormqr)
    # The C API lives alongside its unsupported-SoC stub in cholesky/.
    set(deps_spotrf cholesky)
    set(deps_complex_solver cgetrf cgetri cgetri_batched cmatinv_batched)
    set(deps_complex_qr ${SOLVER_COMPLEX_QR_RUNNER_OPS})
    set(deps_cpotrf_950 ${complex_cholesky})

    if("arch35" IN_LIST SOC_ARCH_DIRS)
        set(deps_syevj_batched syevj)
        set(deps_cheevj_batched cheevj)
        set(deps_cgeqrf cunmqr)
        set(deps_cungqr cunmqr)
        set(deps_cunmqr cungqr)
        set(deps_ccgels cgeqrf cungqr cunmqr)
    endif()
    # The complex QR runner resolves all eight ABI symbols together, including
    # the unsupported-architecture stubs. Library-only builds skip this step.
    set(test_deps_cgeqrf ${SOLVER_COMPLEX_QR_RUNNER_OPS})
    set(test_deps_cungqr ${SOLVER_COMPLEX_QR_RUNNER_OPS})
    set(test_deps_cunmqr ${SOLVER_COMPLEX_QR_RUNNER_OPS})
    set(test_deps_ccgels ${SOLVER_COMPLEX_QR_RUNNER_OPS})
    if("arch35" IN_LIST SOC_ARCH_DIRS)
        set(deps_cpotrf cpotrf)
        set(deps_cpotrs cpotrf)
        set(deps_cpotri cpotrf)
        set(deps_cpotrf_batched cpotrf)
        set(deps_cpotrs_batched cpotrf)
    else()
        set(deps_cpotrf cholesky)  # shared unsupported-architecture stubs
        set(deps_cpotrs cholesky)
        set(deps_cpotri cholesky)
        set(deps_cpotrf_batched cholesky)
        set(deps_cpotrs_batched cholesky)
    endif()
    if("arch35" IN_LIST SOC_ARCH_DIRS)
        # File tests factor the input or generate a reference Q. The SGELS
        # memory test queries all five workspaces. The complex Cholesky
        # fixture dispatches to all five entries from one translation unit.
        set(test_deps_cholesky cpotrs cpotrs_batched)
        set(test_deps_cgetri cgetrf)
        set(test_deps_cgetri_batched cgetrf)
        set(test_deps_sormqr sgeqrf sorgqr)
        set(test_deps_sgels sorgqr xlarft)
        set(test_deps_cpotri ${complex_cholesky})
        set(test_deps_cpotrs ${complex_cholesky})
        set(test_deps_cpotrf_batched ${complex_cholesky})
        set(test_deps_cpotrs_batched ${complex_cholesky})
    endif()

    set(dirs utils)
    if("${SOLVER_OPS}" STREQUAL "")
        file(GLOB children RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/*")
        foreach(child IN LISTS children)
            if(IS_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/${child}")
                list(APPEND dirs "${child}")
            endif()
        endforeach()
    else()
        set(pending ${SOLVER_OPS})
        if(BUILD_TEST)
            foreach(test IN LISTS TEST_NAMES)
                list(APPEND pending "${test}" ${test_deps_${test}})
            endforeach()
        endif()
        set(visited "")
        while(NOT "${pending}" STREQUAL "")
            list(POP_FRONT pending op)
            if(op IN_LIST visited)
                continue()
            endif()
            list(APPEND visited "${op}")
            if(NOT op MATCHES "^[A-Za-z0-9_]+$" OR op STREQUAL "utils")
                message(FATAL_ERROR "Invalid solver operator: ${op}")
            elseif(op STREQUAL "gesvdj_info")
                # The standalone suite uses only the shared Host API in utils.
                set(needs_gesvdj_info ON PARENT_SCOPE)
            elseif(IS_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/${op}")
                list(APPEND dirs "${op}")
            elseif(NOT DEFINED deps_${op})
                message(FATAL_ERROR "Unknown solver operator: ${op}")
            endif()
            list(APPEND pending ${deps_${op}})
        endwhile()
    endif()

    list(REMOVE_DUPLICATES dirs)
    list(SORT dirs)
    set(${out} "${dirs}" PARENT_SCOPE)
endfunction()

# Resolve the selection before scanning sources or loading local build rules.
set(needs_gesvdj_info OFF)
solver_select_dirs(solver_dirs)

# Standalone Host APIs do not depend on handles, scratch buffers or the matrix kernels.
# Keep the usual utils directory for full builds and mixed operator selections.
if(NOT "${SOLVER_OPS}" STREQUAL "")
    set(other_dirs ${solver_dirs})
    list(FILTER other_dirs EXCLUDE REGEX "^(utils|get_property|get_version|irs_params_[a-z_]+|irs_infos)$")
    if(NOT other_dirs AND NOT needs_gesvdj_info)
        list(REMOVE_ITEM solver_dirs utils)
    endif()
endif()
message(STATUS "Solver source directories: ${solver_dirs}")

file(GLOB BASE_SRC_FILES "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp")
set(OP_SRC_FILES "")
set(ARCH_SRC_FILES "")
set(target_configs "")
set(qr_dirs "")
set(gesvdj_dirs "")
set(needs_catlass OFF)
set(needs_jacobi_info OFF)
set(irs_config_added OFF)
foreach(child IN LISTS solver_dirs)
    # The root project includes these files once the shared library target exists.
    if(child MATCHES "^irs_params_" AND NOT irs_config_added)
        list(APPEND target_configs "${CMAKE_CURRENT_SOURCE_DIR}/utils/irs_params/irs_params.cmake")
        set(irs_config_added ON)
    endif()
    set(op_cmake "${CMAKE_CURRENT_SOURCE_DIR}/${child}/CMakeLists.txt")
    if(EXISTS "${op_cmake}")
        list(APPEND target_configs "${op_cmake}")
    endif()

    if("arch35" IN_LIST SOC_ARCH_DIRS AND child IN_LIST SOLVER_CATLASS_OPS)
        set(needs_catlass ON)
    endif()
    if(child IN_LIST SOLVER_JACOBI_INFO_OPS)
        set(needs_jacobi_info ON)
    endif()
    file(GLOB_RECURSE dir_srcs RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}"
        "${CMAKE_CURRENT_SOURCE_DIR}/${child}/*.cpp")
    foreach(arch_dir IN LISTS ARCH_SPECIFIC_DIRS)
        list(FILTER dir_srcs EXCLUDE REGEX "/${arch_dir}/")
    endforeach()
    if(child IN_LIST SOLVER_BIDIAGONAL_OPS)
        if("arch35" IN_LIST SOC_ARCH_DIRS)
            list(FILTER dir_srcs EXCLUDE REGEX "/${child}_unsupported[.]cpp$")
        endif()
    endif()
    if(child IN_LIST SOLVER_GESVDJ_INFO_OPS)
        set(needs_gesvdj_info ON)
        list(APPEND gesvdj_dirs "${child}")
        list(FILTER dir_srcs EXCLUDE REGEX "/${child}_unsupported[.]cpp$")
    endif()
    if(child IN_LIST SOLVER_COMPLEX_QR_OPS)
        list(APPEND qr_dirs "${child}")
        # utils/CMakeLists.txt adds the selected ABI stubs as native C++ sources.
        list(FILTER dir_srcs EXCLUDE REGEX "/${child}_unsupported[.]cpp$")
    endif()
    list(TRANSFORM dir_srcs PREPEND "${CMAKE_CURRENT_SOURCE_DIR}/")
    list(APPEND OP_SRC_FILES ${dir_srcs})
    foreach(arch_dir IN LISTS SOC_ARCH_DIRS)
        file(GLOB_RECURSE arch_srcs "${CMAKE_CURRENT_SOURCE_DIR}/${child}/${arch_dir}/*.cpp")
        list(APPEND ARCH_SRC_FILES ${arch_srcs})
    endforeach()
endforeach()

# The Jacobi parameter API is shared only by solvers using the same info object.
if(NOT "${SOLVER_OPS}" STREQUAL "" AND NOT needs_jacobi_info)
    list(FILTER OP_SRC_FILES EXCLUDE REGEX "/utils/jacobi/")
endif()

if(NOT "${SOLVER_OPS}" STREQUAL "" AND NOT needs_gesvdj_info)
    list(FILTER OP_SRC_FILES EXCLUDE REGEX "/utils/gesvdj/")
endif()

# cmatinv_batched provides its own vector inverse in cmatinv_batched_kernel.cpp.
# It shares ComplexSolverFillInfo with complex LU, but never calls the Cube updates.
# CCgesv has its own LU factorization; its argument checks reject through ComplexSolver::Reject, which uses
# ComplexSolverFillInfo from complex_solver_kernel.cpp.
if(NOT "cgetrf" IN_LIST solver_dirs AND NOT "cgetri" IN_LIST solver_dirs)
    list(FILTER OP_SRC_FILES EXCLUDE REGEX "/utils/complex_solver_cube[.]cpp$")
    if(NOT "cmatinv_batched" IN_LIST solver_dirs AND NOT "ccgesv" IN_LIST solver_dirs)
        list(FILTER OP_SRC_FILES EXCLUDE REGEX "/utils/complex_solver_kernel[.]cpp$")
    endif()
endif()

set(SOLVER_TARGET_CONFIGS "${target_configs}" PARENT_SCOPE)
set(SOLVER_NEEDS_CATLASS "${needs_catlass}" PARENT_SCOPE)
set(SOLVER_COMPLEX_QR_DIRS "${qr_dirs}" PARENT_SCOPE)
set(SOLVER_GESVDJ_DIRS "${gesvdj_dirs}" PARENT_SCOPE)

set(ALL_SOLVER_SRC_FILES
    ${BASE_SRC_FILES}
    ${OP_SRC_FILES}
    ${ARCH_SRC_FILES}
    PARENT_SCOPE
)
