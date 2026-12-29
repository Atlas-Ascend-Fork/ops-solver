# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

# 公共参数对象的 C 接口检查不依赖设备、LAPACK 或 GoogleTest。
add_executable(syevj_test syevj_test.c)
target_include_directories(syevj_test PRIVATE
    "${CMAKE_SOURCE_DIR}/include"
    "$ENV{LINUX_INCLUDE_PATH}"
)
target_link_libraries(syevj_test PRIVATE
    ${OPS_SOLVER}
    "$ENV{EAGER_LIBRARY_PATH}/libascendcl.so"
)

add_test(NAME syevj_info_c_api COMMAND syevj_test)
set_tests_properties(syevj_info_c_api PROPERTIES LABELS "syevj;cpu;abi" TIMEOUT 90)
set(syevj_tests syevj_info_c_api)

# Ssyevj 计算接口仅在 Ascend 950 上构建。基础库将一致性测试登记到构建目录的测试清单，
# build.sh --run 和冒烟脚本据此运行 syevj_lapack_test。
if("arch35" IN_LIST SOC_ARCH_DIRS)
    target_compile_definitions(syevj_test PRIVATE HAVE_SSYEVJ)
    add_executable(syevj_lapack_test syevj_lapack_test.cpp)
    target_include_directories(syevj_lapack_test PRIVATE
        "${CMAKE_SOURCE_DIR}/include"
        "$ENV{LINUX_INCLUDE_PATH}"
    )
    # 直接读取源码树里的用例表，启动目录不影响路径，修改 CSV 后无需重新编译。
    target_compile_definitions(syevj_lapack_test PRIVATE
        SSYEVJ_TEST_CSV="${CMAKE_CURRENT_SOURCE_DIR}/ssyevj_test.csv"
    )
    # 先链接引用 ACL 函数的静态框架库，再链接 ACL 运行库。
    include("${CMAKE_SOURCE_DIR}/tests/common/framework/framework.cmake")
    solver_test_link_framework(syevj_lapack_test)
    target_link_libraries(syevj_lapack_test PRIVATE
        ${OPS_SOLVER}
        "$ENV{EAGER_LIBRARY_PATH}/libascendcl.so"
    )
    target_compile_options(syevj_lapack_test PRIVATE -fno-fast-math -ffp-contract=off)

    add_test(NAME ssyevj_lapack COMMAND syevj_lapack_test)
    set_tests_properties(ssyevj_lapack PROPERTIES RESOURCE_LOCK solver_npu LABELS "syevj;npu" TIMEOUT 300)
    list(APPEND syevj_tests ssyevj_lapack)
endif()

if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.22)
    set_property(TEST ${syevj_tests} PROPERTY ENVIRONMENT_MODIFICATION
        "LD_LIBRARY_PATH=path_list_prepend:$<TARGET_FILE_DIR:${OPS_SOLVER}>")
endif()
