# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

if(SOLVER_TEST_ARCH AND NOT SOLVER_TEST_ARCH STREQUAL "arch35")
    message(WARNING "cheevj_batched tests require Ascend950, skipping on ${SOC_VERSION_LOWER}")
    return()
endif()

add_executable(cheevj_batched_test cheevj_batched_test.cpp)
target_compile_definitions(cheevj_batched_test PRIVATE
    CHEEVJ_BATCHED_TEST_CSV="${CMAKE_CURRENT_SOURCE_DIR}/cheevj_batched_test.csv"
)
target_include_directories(cheevj_batched_test PRIVATE
    "${CMAKE_SOURCE_DIR}/include"
    "$ENV{LINUX_INCLUDE_PATH}"
)
include("${CMAKE_SOURCE_DIR}/tests/common/framework/framework.cmake")
solver_test_link_framework(cheevj_batched_test)
target_link_libraries(cheevj_batched_test PRIVATE
    ${OPS_SOLVER}
    "$ENV{EAGER_LIBRARY_PATH}/libascendcl.so"
)
target_compile_options(cheevj_batched_test PRIVATE -fno-fast-math -ffp-contract=off)

add_test(NAME cheevj_batched_lapack COMMAND cheevj_batched_test)
set_tests_properties(cheevj_batched_lapack PROPERTIES RESOURCE_LOCK solver_npu LABELS "cheevj_batched;npu" TIMEOUT 300)
if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.22)
    set_property(TEST cheevj_batched_lapack PROPERTY ENVIRONMENT_MODIFICATION
        "LD_LIBRARY_PATH=path_list_prepend:$<TARGET_FILE_DIR:${OPS_SOLVER}>")
endif()
