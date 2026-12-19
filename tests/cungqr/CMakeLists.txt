# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

if(SOLVER_TEST_ARCH AND NOT SOLVER_TEST_ARCH STREQUAL "arch35")
    message(WARNING "cungqr tests require Ascend950, skipping on ${SOC_VERSION_LOWER}")
else()
    add_executable(cungqr_test cungqr_test.cpp)
    target_include_directories(cungqr_test PRIVATE
        ${CMAKE_SOURCE_DIR}/include ${CMAKE_SOURCE_DIR}/tests/utils $ENV{LINUX_INCLUDE_PATH})
    target_link_libraries(cungqr_test PRIVATE
        ${OPS_SOLVER} ${ASCEND_CANN_PACKAGE_PATH}/lib64/libascendcl.so)
endif()

set(QR_ADAPTER_TARGET cungqr)
include(${CMAKE_CURRENT_LIST_DIR}/../complex_qr/adapter.cmake)
