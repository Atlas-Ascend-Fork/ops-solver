# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

if(SOLVER_TEST_ARCH AND NOT SOLVER_TEST_ARCH STREQUAL "arch35")
    # 复数 LU 求解为 950 专属（其他架构返回 ARCH_MISMATCH），测试断言 SUCCESS 必失败，
    # 按 SoC 门控跳过。
    message(WARNING "ccgesv tests require Ascend950, skipping on ${SOC_VERSION_LOWER}")
    return()
endif()

add_executable(ccgesv_test
    ccgesv_test.cpp
)

target_include_directories(ccgesv_test PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    $ENV{LINUX_INCLUDE_PATH}
)

# 自检套件以系统 LAPACK 的求解结果为验收标准。只链接基础库，不登记为测试程序：
# 本程序同时是声明式冒烟套件的入口，由冒烟脚本以 --files 方式运行。
# 基础库必须排在 ACL 运行库之前：它是对 ACL 函数有引用的静态库，
# 排在后面时链接器无法再用前面的运行库解析这些引用。
include(${CMAKE_SOURCE_DIR}/tests/common/framework/framework.cmake)
solver_test_link_framework_lib(ccgesv_test)
target_link_libraries(ccgesv_test PRIVATE
    ${OPS_SOLVER}
    $ENV{EAGER_LIBRARY_PATH}/libascendcl.so
)
# 残差和参考解在主机上以双精度计算，关闭乘加融合和快速数学优化，与仓库内其他数值测试一致。
target_compile_options(ccgesv_test PRIVATE -fno-fast-math -ffp-contract=off)

# 以 LAPACK CGESV 为标准的 GoogleTest 一致性测试。基础库会把它登记到构建目录的测试清单，
# build.sh --run 与冒烟脚本据此运行它，退出码 0 即通过。
add_executable(ccgesv_lapack_test
    ccgesv_lapack_test.cpp
)

target_include_directories(ccgesv_lapack_test PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    $ENV{LINUX_INCLUDE_PATH}
)

# 框架库必须排在 ACL 运行库之前：它是对 ACL 函数有引用的静态库，
# 排在后面时链接器无法再用前面的运行库解析这些引用。
include(${CMAKE_SOURCE_DIR}/tests/common/framework/framework.cmake)
solver_test_link_framework(ccgesv_lapack_test)
target_link_libraries(ccgesv_lapack_test PRIVATE
    ${OPS_SOLVER}
    $ENV{EAGER_LIBRARY_PATH}/libascendcl.so
)
# 残差检查依赖主机浮点计算的结果，关闭乘加融合和快速数学优化，与仓库内其他数值测试一致。
target_compile_options(ccgesv_lapack_test PRIVATE -fno-fast-math -ffp-contract=off)
