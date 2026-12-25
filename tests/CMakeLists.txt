# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

if(BUILD_TEST)
    if(TARGET "${OPS_SOLVER}")
        # TEST_NAMES selects tests independently of the library's SOLVER_OPS.
        # Only infer default suites when the caller did not request specific tests.
        if("${TEST_NAMES}" STREQUAL "")
            file(GLOB irs_tests RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/irs_params_*")
            foreach(api IN ITEMS ${irs_tests} get_property get_version)
                if(("${SOLVER_OPS}" STREQUAL "" OR api IN_LIST SOLVER_OPS)
                   AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${api}/CMakeLists.txt")
                    list(APPEND TEST_NAMES "${api}")
                endif()
            endforeach()
        endif()
        list(REMOVE_DUPLICATES TEST_NAMES)
        if("${TEST_NAMES}" MATCHES "(^|;)irs_params_")
            include(common/irs_params/CMakeLists.txt)
        endif()
    endif()

    # 各 tests/*/CMakeLists.txt 通过 $ENV{LINUX_INCLUDE_PATH} / $ENV{EAGER_LIBRARY_PATH} 定位 ACL 头文件
    # 与运行库，这两个变量只在 build.sh 里导出。按 README 直接调用 cmake（只 source set_env.sh）时
    # 它们为空：configure 仍然成功，直到编译/链接才报 acl/acl.h 找不到、-lascendcl 链接失败。
    # 这里在变量缺省时回退到 CANN 安装路径；build.sh 导出的值优先，保持原有行为不变。
    if(ASCEND_CANN_PACKAGE_PATH)
        if("$ENV{LINUX_INCLUDE_PATH}" STREQUAL "")
            set(ENV{LINUX_INCLUDE_PATH} "${ASCEND_CANN_PACKAGE_PATH}/include")
        endif()
        if("$ENV{EAGER_LIBRARY_PATH}" STREQUAL "")
            set(ENV{EAGER_LIBRARY_PATH} "${ASCEND_CANN_PACKAGE_PATH}/lib64")
        endif()
    endif()

    foreach(TEST_NAME ${TEST_NAMES})
        if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/${TEST_NAME})
            # build.sh creates a fresh tree for one configuration. Its runners
            # expect tests/<op>/<binary> even with a multi-config generator.
            if(BUILD_TEST AND CMAKE_CONFIGURATION_TYPES)
                set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "$<1:${CMAKE_CURRENT_BINARY_DIR}/${TEST_NAME}>")
            endif()
            add_subdirectory(${TEST_NAME})
        else()
            message(FATAL_ERROR "TEST directory not found: ${TEST_NAME}")
        endif()
    endforeach()
endif()
