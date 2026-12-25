# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# Exercise the public ABI before aclInit, using the shared library from this build.
add_executable(solver_property_test get_property_test.cpp)
target_include_directories(solver_property_test PRIVATE
    ${CMAKE_SOURCE_DIR}/include ${ASCEND_CANN_PACKAGE_PATH}/include)
target_link_libraries(solver_property_test PRIVATE
    ${OPS_SOLVER} ${ASCEND_CANN_PACKAGE_PATH}/lib64/libascendcl.so)
target_link_options(solver_property_test PRIVATE
    "-Wl,-rpath-link,$<TARGET_FILE_DIR:${OPS_SOLVER}>:${ASCEND_CANN_PACKAGE_PATH}/lib64")
string(REGEX MATCH "^[0-9]+[.][0-9]+[.][0-9]+" expected_version "${OPS_SOLVER_RUN_VERSION}")
set(property_library_path "$<TARGET_FILE_DIR:${OPS_SOLVER}>:${ASCEND_CANN_PACKAGE_PATH}/lib64")
if(NOT "$ENV{LD_LIBRARY_PATH}" STREQUAL "")
    string(APPEND property_library_path ":$ENV{LD_LIBRARY_PATH}")
endif()
add_test(NAME solver_property COMMAND solver_property_test "${expected_version}")
set_tests_properties(solver_property PROPERTIES LABELS "common;cpu;abi" TIMEOUT 30
    ENVIRONMENT "LD_LIBRARY_PATH=${property_library_path}")
