# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# Pure host translation units: compiled as C++ so that the standard library facilities they use
# (std::mutex, thread_local, getenv) never depend on the ASC host compiler.
set_source_files_properties(
    "${CMAKE_CURRENT_LIST_DIR}/aclsolver_auxiliary.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/aclsolver_scratch.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/aclsolver_logger.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/aclsolver_params.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/jacobi/syevj_info.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/gesvdj/aclsolver_gesvdj_info.cpp"
    PROPERTIES LANGUAGE CXX)

if(NOT SOLVER_COMPLEX_QR_DIRS)
    return()
endif()

if("arch35" IN_LIST SOC_ARCH_DIRS)
    # Shared family sources are nested below utils/complex_qr, outside the
    # repository's direct src/<operator>/arch35 discovery pattern.
    file(GLOB COMPLEX_QR_SHARED_SOURCES CONFIGURE_DEPENDS
        "${CMAKE_CURRENT_LIST_DIR}/complex_qr/arch35/*.cpp")
    list(APPEND ALL_SOLVER_SRC_FILES ${COMPLEX_QR_SHARED_SOURCES})
    set_source_files_properties(${COMPLEX_QR_SHARED_SOURCES} PROPERTIES LANGUAGE ASC)
    # The paired CANN profiler requires bounded panel VF loops to be materialized.
    # Apply this only to the affected sources; retain shared optimization flags.
    set_property(SOURCE
        "${CMAKE_CURRENT_LIST_DIR}/../cgeqrf/arch35/cgeqrf_panel_kernel.cpp"
        "${CMAKE_CURRENT_LIST_DIR}/../cunmqr/arch35/complex_qr_pack_reflectors_kernel.cpp"
        APPEND PROPERTY COMPILE_OPTIONS
        -Xaicore-start -mllvm -enable-hiipu-vf-loop-unroll=true -Xaicore-end)
    target_link_libraries(${OPS_SOLVER} PRIVATE register)
else()
    # A native Host source retains the public ABI without compiling arch35 kernels.
    target_include_directories(${OPS_SOLVER} PRIVATE ${ASCEND_CANN_PACKAGE_PATH}/include)
    set(COMPLEX_QR_UNSUPPORTED_SOURCES "")
    foreach(op IN LISTS SOLVER_COMPLEX_QR_DIRS)
        list(APPEND COMPLEX_QR_UNSUPPORTED_SOURCES
            "${CMAKE_CURRENT_LIST_DIR}/../${op}/${op}_unsupported.cpp")
    endforeach()
    list(APPEND ALL_SOLVER_SRC_FILES ${COMPLEX_QR_UNSUPPORTED_SOURCES})
    set_source_files_properties(${COMPLEX_QR_UNSUPPORTED_SOURCES} PROPERTIES LANGUAGE CXX)
    # Keep the ASC link driver and its runtime search paths when adding native C++.
    set_property(TARGET ${OPS_SOLVER} PROPERTY LINKER_LANGUAGE ASC)
endif()
