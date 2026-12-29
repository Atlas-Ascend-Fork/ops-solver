# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

add_executable(irs_infos_test irs_infos_test.cpp)
target_include_directories(irs_infos_test PRIVATE
    ${CMAKE_SOURCE_DIR}/include ${CMAKE_SOURCE_DIR}/src/irs_infos ${ASCEND_CANN_PACKAGE_PATH}/include)
if(SOC_VERSION_LOWER MATCHES "^ascend950")
    target_compile_definitions(irs_infos_test PRIVATE OPS_SOLVER_IRS_ASCEND950=1)
endif()
target_link_libraries(irs_infos_test PRIVATE
    ${OPS_SOLVER} ${ASCEND_CANN_PACKAGE_PATH}/lib64/libascendcl.so)
target_link_options(irs_infos_test PRIVATE
    "-Wl,-rpath-link,$<TARGET_FILE_DIR:${OPS_SOLVER}>:${ASCEND_CANN_PACKAGE_PATH}/lib64")

set(irs_infos_library_path "$<TARGET_FILE_DIR:${OPS_SOLVER}>:${ASCEND_CANN_PACKAGE_PATH}/lib64")
if(NOT "$ENV{LD_LIBRARY_PATH}" STREQUAL "")
    string(APPEND irs_infos_library_path ":$ENV{LD_LIBRARY_PATH}")
endif()
add_test(NAME aclsolverDnIRSInfos COMMAND irs_infos_test)
if(SOC_VERSION_LOWER MATCHES "^ascend950")
    set_tests_properties(aclsolverDnIRSInfos PROPERTIES
        LABELS "common;npu;abi;solver_irs_infos" RESOURCE_LOCK solver_npu TIMEOUT 120
        ENVIRONMENT "LD_LIBRARY_PATH=${irs_infos_library_path}")
else()
    set_tests_properties(aclsolverDnIRSInfos PROPERTIES
        LABELS "common;cpu;abi;solver_irs_infos" TIMEOUT 30
        ENVIRONMENT "LD_LIBRARY_PATH=${irs_infos_library_path}")
endif()
