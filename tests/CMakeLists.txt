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
            add_subdirectory(${TEST_NAME})
        else()
            message(FATAL_ERROR "TEST directory not found: ${TEST_NAME}")
        endif()
    endforeach()

    # Direct CMake builds may omit TEST_NAMES. Standalone probes have no solver target.
    if(TARGET "${OPS_SOLVER}")
        foreach(version_api IN ITEMS get_property get_version)
            if(("${SOLVER_OPS}" STREQUAL "" OR version_api IN_LIST SOLVER_OPS)
               AND NOT version_api IN_LIST TEST_NAMES)
                add_subdirectory(${version_api})
            endif()
        endforeach()
    endif()
endif()
