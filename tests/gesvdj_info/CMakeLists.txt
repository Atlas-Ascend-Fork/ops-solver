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
    message(WARNING "gesvdj_info tests require Ascend950, skipping on ${SOC_VERSION_LOWER}")
    return()
endif()

add_executable(gesvdj_info_test gesvdj_info_test.cpp)
target_compile_features(gesvdj_info_test PRIVATE cxx_std_17)
target_include_directories(gesvdj_info_test PRIVATE
    "${PROJECT_SOURCE_DIR}/include" "${ASCEND_CANN_PACKAGE_PATH}/include")
# Keep src/utils/assert.h out of the system <cassert> search path.
target_compile_options(gesvdj_info_test PRIVATE "-iquote${PROJECT_SOURCE_DIR}/src/utils")
target_link_libraries(gesvdj_info_test PRIVATE ${OPS_SOLVER} "${ASCEND_CANN_PACKAGE_PATH}/lib64/libascendcl.so")
set(gesvdj_library_path "$<TARGET_FILE_DIR:${OPS_SOLVER}>:${ASCEND_CANN_PACKAGE_PATH}/lib64")
if(NOT "$ENV{LD_LIBRARY_PATH}" STREQUAL "")
    string(APPEND gesvdj_library_path ":$ENV{LD_LIBRARY_PATH}")
endif()
add_test(NAME aclsolverDnGesvdjInfo COMMAND gesvdj_info_test --device)
set_tests_properties(aclsolverDnGesvdjInfo PROPERTIES LABELS "gesvdj_info;npu;abi;solver_gesvdj_info"
    RESOURCE_LOCK solver_npu TIMEOUT 180 ENVIRONMENT "LD_LIBRARY_PATH=${gesvdj_library_path}")
