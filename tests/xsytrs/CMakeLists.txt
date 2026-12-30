# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------


if(SOLVER_TEST_ARCH AND NOT SOLVER_TEST_ARCH STREQUAL "arch35")
    message(WARNING "xsytrs tests require Ascend950, skipping on ${SOC_VERSION_LOWER}")
    return()
endif()

include("${CMAKE_SOURCE_DIR}/tests/common/framework/framework.cmake")
add_executable(xsytrs_test xsytrs_test.cpp)
add_executable(xsytrs_lapack_test xsytrs_lapack_test.cpp st/xsytrs_boundary.cpp)
foreach(test_target IN ITEMS xsytrs_test xsytrs_lapack_test)
    target_include_directories(${test_target} PRIVATE "${CMAKE_SOURCE_DIR}/include" "$ENV{LINUX_INCLUDE_PATH}")
    solver_test_link_framework(${test_target})
    target_link_libraries(${test_target} PRIVATE ${OPS_SOLVER} "$ENV{EAGER_LIBRARY_PATH}/libascendcl.so")
    target_compile_features(${test_target} PRIVATE cxx_std_17)
    target_compile_options(${test_target} PRIVATE -fno-fast-math -ffp-contract=off)
endforeach()
