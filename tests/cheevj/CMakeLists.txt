# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

# TARGET_DIRECTORY makes source properties visible in the directory where
# ops_solver is defined. It is optional here because CMake added it in 3.18.
# 该配置作用于库目标 OPS_SOLVER，不是测试配置；必须留在 SoC 门控之外，
# 避免 950 构建丢失 -O2/-O3。
if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.18)
    set_property(SOURCE
        ${CMAKE_SOURCE_DIR}/src/cheevj/arch22/cheevj_panel_kernel.cpp
        TARGET_DIRECTORY ${OPS_SOLVER}
        PROPERTY COMPILE_OPTIONS "-O2"
    )
    set_property(SOURCE
        ${CMAKE_SOURCE_DIR}/src/cheevj/arch22/cheevj_host.cpp
        TARGET_DIRECTORY ${OPS_SOLVER}
        PROPERTY COMPILE_OPTIONS "-O3"
    )
endif()

# The A5 Device API uses the conformance framework. The arch22 CLI and its
# declared file cases exercise the independent legacy Host API.
if("arch35" IN_LIST SOC_ARCH_DIRS)
    add_executable(cheevj_test arch35/cheevj_lapack_test.cpp)
    target_compile_definitions(cheevj_test PRIVATE
        CHEEVJ_TEST_CSV="${CMAKE_CURRENT_SOURCE_DIR}/arch35/cheevj_test.csv"
    )
    target_include_directories(cheevj_test PRIVATE "$ENV{LINUX_INCLUDE_PATH}")
    include("${CMAKE_SOURCE_DIR}/tests/common/framework/framework.cmake")
    solver_test_link_framework(cheevj_test)
    target_link_libraries(cheevj_test PRIVATE ${OPS_SOLVER} "$ENV{EAGER_LIBRARY_PATH}/libascendcl.so")
    target_compile_options(cheevj_test PRIVATE -fno-fast-math -ffp-contract=off)

    add_test(NAME cheevj_lapack COMMAND cheevj_test)
    set_tests_properties(cheevj_lapack PROPERTIES RESOURCE_LOCK solver_npu LABELS "cheevj;npu" TIMEOUT 300)
    if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.22)
        set_property(TEST cheevj_lapack PROPERTY ENVIRONMENT_MODIFICATION
            "LD_LIBRARY_PATH=path_list_prepend:$<TARGET_FILE_DIR:${OPS_SOLVER}>")
    endif()
elseif(NOT SOLVER_TEST_ARCH OR SOLVER_TEST_ARCH STREQUAL "arch22")

add_executable(cheevj_test
    cheevj_test.cpp
)

add_executable(cheevj_benchmark
    cheevj_benchmark.cpp
)

add_executable(cheevj_contract_test
    cheevj_contract_test.cpp
)

target_include_directories(cheevj_test PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    $ENV{LINUX_INCLUDE_PATH}
)

target_include_directories(cheevj_benchmark PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    $ENV{LINUX_INCLUDE_PATH}
)

target_include_directories(cheevj_contract_test PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    $ENV{LINUX_INCLUDE_PATH}
)

target_link_libraries(cheevj_test PRIVATE
    ${OPS_SOLVER}
    $ENV{EAGER_LIBRARY_PATH}/libascendcl.so
)

target_link_libraries(cheevj_benchmark PRIVATE
    ${OPS_SOLVER}
    $ENV{EAGER_LIBRARY_PATH}/libascendcl.so
)

target_link_libraries(cheevj_contract_test PRIVATE
    ${OPS_SOLVER}
    $ENV{EAGER_LIBRARY_PATH}/libascendcl.so
)
else()
    message(STATUS "cheevj: building only the Host regression on ${SOC_VERSION_LOWER}")
endif()

# README: the test calls the public API with a null handle and does not
# initialize an ACL device. It is a host-only regression and must build on all
# SoCs, including 950.
add_executable(cheevj_small_scale_host_test
    cheevj_small_scale_host_test.cpp
)

target_include_directories(cheevj_small_scale_host_test PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    $ENV{LINUX_INCLUDE_PATH}
)

target_link_libraries(cheevj_small_scale_host_test PRIVATE
    ${OPS_SOLVER}
    $ENV{EAGER_LIBRARY_PATH}/libascendcl.so
)
