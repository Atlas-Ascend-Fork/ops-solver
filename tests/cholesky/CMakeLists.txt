# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# Standalone test projects can include tests/ without running the root CMakeLists.txt.
if(NOT OPS_SOLVER_VERSION_DEFINITIONS)
    include("${CMAKE_CURRENT_LIST_DIR}/../../cmake/version.cmake")
endif()
add_executable(cholesky_destroy_test destroy_test.cpp ${CMAKE_CURRENT_LIST_DIR}/../../src/utils/aclsolver_auxiliary.cpp)
target_compile_definitions(cholesky_destroy_test PRIVATE ${OPS_SOLVER_VERSION_DEFINITIONS})
target_include_directories(cholesky_destroy_test PRIVATE
    ${CMAKE_CURRENT_LIST_DIR}/../../include ${ASCEND_CANN_PACKAGE_PATH}/include)
add_test(NAME cholesky_destroy_ownership COMMAND cholesky_destroy_test)
set_tests_properties(cholesky_destroy_ownership PROPERTIES LABELS "cholesky;cpu" TIMEOUT 30)

if(SOLVER_TEST_ARCH AND NOT SOLVER_TEST_ARCH STREQUAL "arch35")
    # 非 950 分支保留 ABI 冒烟（ARCH_MISMATCH 负向回归）但不再占用 cholesky_test
    # 目标名：替身二进制会让 build.sh --run 的路径检查（二进制存在）放行，随后
    # gen 正常、替身不产 kernel 输出、verify 读文件失败 → 误记 FAILED。目标改名
    # 后 cholesky_test 路径缺失 + 本 WARNING 命中 build.sh 的 SKIPPED 正则（issue #492）。
    message(WARNING "cholesky tests require Ascend950, skipping on ${SOC_VERSION_LOWER}")
    add_executable(cholesky_arch_mismatch_test unsupported_test.cpp)
    target_include_directories(cholesky_arch_mismatch_test PRIVATE
        ${CMAKE_SOURCE_DIR}/include
        ${ASCEND_CANN_PACKAGE_PATH}/include)
    # 主库 libops_solver.so 携带 CANN 运行时的 DT_NEEDED 依赖；只链 ${OPS_SOLVER}
    # 会让 GNU ld 无法解析其对 aclrt*/rt* 的符号引用（非 950 上 undefined reference）；
    # 补 libascendcl 闭包，与下方 cholesky_test 一致。
    target_link_libraries(cholesky_arch_mismatch_test PRIVATE
        ${OPS_SOLVER} ${ASCEND_CANN_PACKAGE_PATH}/lib64/libascendcl.so)
    add_test(NAME cholesky_arch_mismatch COMMAND cholesky_arch_mismatch_test)
    set_tests_properties(cholesky_arch_mismatch PROPERTIES LABELS "cholesky;cpu;abi" TIMEOUT 30)
    return()
endif()

add_executable(cholesky_test cholesky_test.cpp native_benchmark.cpp)
target_include_directories(cholesky_test PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    ${ASCEND_CANN_PACKAGE_PATH}/include
)
target_link_directories(cholesky_test PRIVATE ${ASCEND_CANN_PACKAGE_PATH}/lib64)
target_link_libraries(cholesky_test PRIVATE ${OPS_SOLVER} ascendcl dl)
add_test(NAME cholesky_c_api_smoke COMMAND cholesky_test --smoke)
find_package(Python3 COMPONENTS Interpreter REQUIRED)
add_test(NAME cholesky_lapack_residual
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test_lapack_residual.py)

add_test(NAME cholesky_numerical_boundaries
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/runner.py
        --library $<TARGET_FILE:${OPS_SOLVER}>
        --sizes 1,8,9,17,32,33,64,65,128,129,141,201,257,509,513,1025,2048
        --batch 7 --nrhs 17
        --output ${CMAKE_CURRENT_BINARY_DIR}/numerical-boundaries.json)
add_test(NAME cholesky_numerical_large
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/runner.py
        --library $<TARGET_FILE:${OPS_SOLVER}>
        --sizes 4096 --batch 1 --nrhs 128 --padding 8
        --output ${CMAKE_CURRENT_BINARY_DIR}/numerical-large.json)
add_test(NAME cholesky_contracts
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/contracts.py
        --library $<TARGET_FILE:${OPS_SOLVER}>
        --output ${CMAKE_CURRENT_BINARY_DIR}/contracts.json)
add_library(cholesky_runtime_faults SHARED runtime_faults.cpp)
target_include_directories(cholesky_runtime_faults PRIVATE ${ASCEND_CANN_PACKAGE_PATH}/include)
target_link_libraries(cholesky_runtime_faults PRIVATE dl)
add_test(NAME cholesky_runtime_failures
    COMMAND ${CMAKE_COMMAND} -E env "LD_PRELOAD=$<TARGET_FILE:cholesky_runtime_faults>"
        ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test_runtime_failures.py
        --library $<TARGET_FILE:${OPS_SOLVER}>
        --output ${CMAKE_CURRENT_BINARY_DIR}/runtime-failures.json)
# libops_solver.so 依赖同目录的 libcholesky_simt.so，而主库本身不带 RUNPATH：上面五个用例按路径
# 加载主库时，加载器不会到主库所在目录解析它的依赖，LD_LIBRARY_PATH 缺少构建库目录时直接报
# libcholesky_simt.so: cannot open shared object file。这里对齐 build.sh --run 的做法，把构建库
# 目录前置到 LD_LIBRARY_PATH；调用方未设置该变量时不留尾随空项（空项会被解释为当前目录）。
if(DEFINED ENV{LD_LIBRARY_PATH} AND NOT "$ENV{LD_LIBRARY_PATH}" STREQUAL "")
    set(CHOLESKY_TEST_LD_LIBRARY_PATH
        "$<TARGET_FILE_DIR:${OPS_SOLVER}>:$ENV{LD_LIBRARY_PATH}")
else()
    set(CHOLESKY_TEST_LD_LIBRARY_PATH "$<TARGET_FILE_DIR:${OPS_SOLVER}>")
endif()
set_tests_properties(cholesky_c_api_smoke cholesky_numerical_boundaries
    cholesky_numerical_large cholesky_contracts cholesky_runtime_failures PROPERTIES
    LABELS "cholesky;npu"
    RESOURCE_LOCK solver_npu
    TIMEOUT 1200
    ENVIRONMENT "LD_LIBRARY_PATH=${CHOLESKY_TEST_LD_LIBRARY_PATH};OPENBLAS_NUM_THREADS=8;OMP_NUM_THREADS=8")
set_tests_properties(cholesky_lapack_residual PROPERTIES
    LABELS "cholesky;cpu" TIMEOUT 120)
