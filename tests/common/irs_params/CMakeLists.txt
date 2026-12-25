# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

set(irs_test_dir "${CMAKE_CURRENT_LIST_DIR}")
add_library(irs_params_test_main OBJECT "${irs_test_dir}/irs_params_test_main.cpp")
target_include_directories(irs_params_test_main PUBLIC
    "${irs_test_dir}" "${irs_test_dir}/../../../include" "${irs_test_dir}/../../../src"
    "${ASCEND_CANN_PACKAGE_PATH}/include")
if(SOC_VERSION_LOWER MATCHES "^ascend950")
    target_compile_definitions(irs_params_test_main PRIVATE OPS_SOLVER_IRS_ASCEND950=1)
endif()

# For a partial library the fixture prepares missing dependencies locally.
# The API being tested is always linked from the selected shared library.
if(NOT "${SOLVER_OPS}" STREQUAL "")
    foreach(dependency IN ITEMS create destroy set_solver_precisions set_max_iters set_max_iters_inner get_max_iters)
        if(NOT "irs_params_${dependency}" IN_LIST SOLVER_OPS)
            string(TOUPPER "${dependency}" suffix)
            target_compile_definitions(irs_params_test_main PUBLIC "OPS_SOLVER_IRS_NO_${suffix}=1")
        endif()
    endforeach()
endif()

set(irs_params_library_path "$<TARGET_FILE_DIR:${OPS_SOLVER}>:${ASCEND_CANN_PACKAGE_PATH}/lib64")
if(NOT "$ENV{LD_LIBRARY_PATH}" STREQUAL "")
    string(APPEND irs_params_library_path ":$ENV{LD_LIBRARY_PATH}")
endif()

function(add_irs_params_test api name)
    set(target "irs_params_${name}_test")
    add_executable(${target} "${target}.cpp")
    target_link_libraries(${target} PRIVATE
        irs_params_test_main ${OPS_SOLVER} "${ASCEND_CANN_PACKAGE_PATH}/lib64/libascendcl.so")
    target_link_options(${target} PRIVATE
        "-Wl,-rpath-link,$<TARGET_FILE_DIR:${OPS_SOLVER}>:${ASCEND_CANN_PACKAGE_PATH}/lib64")
    if(SOC_VERSION_LOWER MATCHES "^ascend950")
        add_test(NAME ${api} COMMAND ${target})
        # Each test process initializes and resets device 0.
        set_tests_properties(${api} PROPERTIES LABELS "common;npu;abi;solver_irs_params"
            RESOURCE_LOCK solver_npu TIMEOUT 120 ENVIRONMENT "LD_LIBRARY_PATH=${irs_params_library_path}")
    else()
        add_test(NAME ${api}_arch_mismatch COMMAND ${target})
        set_tests_properties(${api}_arch_mismatch PROPERTIES LABELS "common;cpu;abi;solver_irs_params"
            TIMEOUT 30 ENVIRONMENT "LD_LIBRARY_PATH=${irs_params_library_path}")
    endif()
endfunction()
