# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

if(NOT "arch35" IN_LIST SOC_ARCH_DIRS)
    set_source_files_properties("${CMAKE_CURRENT_LIST_DIR}/cholesky_unsupported.cpp" PROPERTIES LANGUAGE CXX)
    return()
endif()

# Pure SIMT needs a separate device link from the SIMD/Cube objects in ops_solver.
set(cholesky_arch_dir "${CMAKE_CURRENT_LIST_DIR}/arch35")
list(REMOVE_ITEM ALL_SOLVER_SRC_FILES
    "${CMAKE_CURRENT_LIST_DIR}/cholesky_unsupported.cpp"
    "${cholesky_arch_dir}/cholesky_simt.cpp")
set_source_files_properties("${cholesky_arch_dir}/cholesky_host.cpp" PROPERTIES LANGUAGE CXX)
set_source_files_properties(
    "${cholesky_arch_dir}/cholesky_cube.cpp"
    "${cholesky_arch_dir}/cholesky_vector.cpp"
    PROPERTIES COMPILE_OPTIONS "-O3")

add_library(cholesky_simt SHARED "${cholesky_arch_dir}/cholesky_simt.cpp")
set_target_properties(cholesky_simt PROPERTIES LINKER_LANGUAGE ASC SKIP_BUILD_RPATH TRUE)
target_include_directories(cholesky_simt PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include" "${ASCEND_CANN_PACKAGE_PATH}/include")
target_compile_options(cholesky_simt PRIVATE --npu-arch=${NPU_ARCH} --enable-simt -O2)
target_link_options(cholesky_simt PRIVATE --npu-arch=${NPU_ARCH} --enable-simt
    -Wl,-z,relro -Wl,-z,now -Wl,-s)
target_link_directories(cholesky_simt PRIVATE "${ASCEND_CANN_PACKAGE_PATH}/lib64")
target_link_libraries(cholesky_simt PRIVATE ascendcl)
target_link_libraries(${OPS_SOLVER} PRIVATE cholesky_simt)
install(TARGETS cholesky_simt LIBRARY DESTINATION lib64)
