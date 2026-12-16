# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

if("arch35" IN_LIST SOC_ARCH_DIRS AND NOT TARGET ${QR_ADAPTER_TARGET}_adapter)
    add_library(${QR_ADAPTER_TARGET}_adapter SHARED
        ${CMAKE_SOURCE_DIR}/tests/${QR_ADAPTER_TARGET}/${QR_ADAPTER_TARGET}_adapter.cpp)
    target_include_directories(${QR_ADAPTER_TARGET}_adapter PRIVATE
        ${CMAKE_SOURCE_DIR}/include ${ASCEND_CANN_PACKAGE_PATH}/include)
    target_link_libraries(${QR_ADAPTER_TARGET}_adapter PRIVATE
        ${OPS_SOLVER} ${ASCEND_CANN_PACKAGE_PATH}/lib64/libascendcl.so)
    target_link_options(${QR_ADAPTER_TARGET}_adapter PRIVATE -Wl,--no-undefined)
    # Standalone-only：in-tree 构建（build.sh --pkg）不得把测试 adapter 装进发布包；
    # 测试运行只消费构建树内的 so，安装规则无消费方。若独立构建确需安装，
    # 目录与主库 lib64 对齐（issue #355）。
    if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
        install(TARGETS ${QR_ADAPTER_TARGET}_adapter LIBRARY DESTINATION lib64)
    endif()
endif()

if(NOT "arch35" IN_LIST SOC_ARCH_DIRS AND NOT TARGET ${QR_ADAPTER_TARGET}_arch_mismatch)
    add_executable(${QR_ADAPTER_TARGET}_arch_mismatch ${CMAKE_SOURCE_DIR}/tests/complex_qr/arch_mismatch.c)
    target_include_directories(${QR_ADAPTER_TARGET}_arch_mismatch PRIVATE
        ${CMAKE_SOURCE_DIR}/include ${ASCEND_CANN_PACKAGE_PATH}/include)
    # 主库 libops_solver.so 携带 CANN 运行时的 DT_NEEDED 依赖；只链 ${OPS_SOLVER}
    # 会让 GNU ld 无法解析其对 aclrt*/rt* 的符号引用（非 950 上 undefined reference）；
    # 补 libascendcl 闭包，与上方 950 adapter 一致。
    target_link_libraries(${QR_ADAPTER_TARGET}_arch_mismatch PRIVATE
        ${OPS_SOLVER} ${ASCEND_CANN_PACKAGE_PATH}/lib64/libascendcl.so)
endif()

# if(TEST ...) 只能看到当前目录登记的用例：adapter.cmake 被 tests/complex_qr 与
# tests/<op> 各 include 一次，两处都会登记同名用例，改用全局属性去重
get_property(QR_TEST_REGISTERED GLOBAL PROPERTY _CQR_TEST_${QR_ADAPTER_TARGET})
if("arch35" IN_LIST SOC_ARCH_DIRS AND NOT QR_TEST_REGISTERED)
    # 用 bash 包装在子进程内 unset COMPLEX_QR_CASES_ROOT：cmake -E env 的 --unset
    # 选项需 CMake 3.22，本仓声明的最低版本为 3.16（CMakeLists.txt），低版本 ctest
    # 会因未知选项直接失败（issue #321）。
    add_test(NAME ${QR_ADAPTER_TARGET}_independent
        COMMAND bash -c "unset COMPLEX_QR_CASES_ROOT; exec bash \"$1\" \"$2\""
            _ "${CMAKE_SOURCE_DIR}/tests/${QR_ADAPTER_TARGET}/run_tests.sh" "${CMAKE_BINARY_DIR}")
    set_tests_properties(${QR_ADAPTER_TARGET}_independent PROPERTIES
        RESOURCE_LOCK solver_npu TIMEOUT 600 LABELS "npu;operator")
    set_property(GLOBAL PROPERTY _CQR_TEST_${QR_ADAPTER_TARGET} TRUE)
endif()
