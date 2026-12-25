# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

cmake_minimum_required(VERSION 3.18)

# 实数 LU 为 950 专属实现（tests/sgetrf/README.md「支持的产品」仅 Ascend 950PR，
# 接口文档产品表 A2/A3 为待验证）。非 950 构建下 kernel 不可执行，测试断言
# SUCCESS 必失败：对齐 #488/#491 的门控口径，configure 期告警后计入 SKIPPED。
# 独立构建（未定义 SOC_VERSION_LOWER）不门控，由调用方提供匹配架构的固定库。
if(SOLVER_TEST_ARCH AND NOT SOLVER_TEST_ARCH STREQUAL "arch35")
    message(WARNING "sgetrf tests require Ascend950, skipping on ${SOC_VERSION_LOWER}")
    return()
endif()

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(sgetrf_tests LANGUAGES CXX)
    set(OPS_SOLVER_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../.." CACHE PATH "ops-solver source root")
    set(OPS_SOLVER_LIBRARY "" CACHE FILEPATH "fixed libops_solver.so")
    if(NOT EXISTS "${OPS_SOLVER_LIBRARY}")
        message(FATAL_ERROR "Set OPS_SOLVER_LIBRARY to the fixed libops_solver.so")
    endif()
    set(OPS_SOLVER "${OPS_SOLVER_LIBRARY}")
elseif(NOT DEFINED OPS_SOLVER_SOURCE_DIR)
    set(OPS_SOLVER_SOURCE_DIR "${CMAKE_SOURCE_DIR}")
endif()

find_path(sgetrf_ACL_INCLUDE acl/acl.h
    HINTS "${ASCEND_CANN_PACKAGE_PATH}/include" "$ENV{ASCEND_HOME_PATH}/include" REQUIRED)
find_library(sgetrf_ACL_LIBRARY ascendcl
    HINTS "${ASCEND_CANN_PACKAGE_PATH}/lib64" "$ENV{ASCEND_HOME_PATH}/lib64" REQUIRED)

add_library(sgetrf_adapter SHARED sgetrf_adapter.cpp)
target_compile_features(sgetrf_adapter PRIVATE cxx_std_17)
target_include_directories(sgetrf_adapter PRIVATE "${OPS_SOLVER_SOURCE_DIR}/include" "${sgetrf_ACL_INCLUDE}")
target_link_libraries(sgetrf_adapter PRIVATE ${OPS_SOLVER} "${sgetrf_ACL_LIBRARY}")
set_target_properties(sgetrf_adapter PROPERTIES OUTPUT_NAME sgetrf_adapter INSTALL_RPATH "$ORIGIN")
# Standalone-only：in-tree 构建（build.sh --pkg）不得把测试 adapter 装进发布包（issue #355）
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    install(TARGETS sgetrf_adapter LIBRARY DESTINATION lib64)
endif()

add_executable(sgetrf_test sgetrf_test.cpp)
target_compile_features(sgetrf_test PRIVATE cxx_std_17)
target_include_directories(sgetrf_test PRIVATE "${OPS_SOLVER_SOURCE_DIR}/include" "${sgetrf_ACL_INCLUDE}")
target_link_libraries(sgetrf_test PRIVATE sgetrf_adapter ${OPS_SOLVER} "${sgetrf_ACL_LIBRARY}")
target_compile_options(sgetrf_test PRIVATE -fno-fast-math -ffp-contract=off)

add_executable(sgetrf_subnormal_pivot_test sgetrf_subnormal_pivot_test.cpp)
target_compile_features(sgetrf_subnormal_pivot_test PRIVATE cxx_std_17)
target_include_directories(sgetrf_subnormal_pivot_test PRIVATE "${OPS_SOLVER_SOURCE_DIR}/include" "${sgetrf_ACL_INCLUDE}")
target_link_libraries(sgetrf_subnormal_pivot_test PRIVATE ${OPS_SOLVER} "${sgetrf_ACL_LIBRARY}")
target_compile_options(sgetrf_subnormal_pivot_test PRIVATE -fno-fast-math -ffp-contract=off)

# 以 LAPACK xGETRF 为标准的 GoogleTest 一致性测试。基础库会把它登记到构建目录的测试清单，
# build.sh --run 与冒烟脚本据此运行它，退出码 0 即通过。单独配置本目录时不构建。
if(NOT CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    add_executable(sgetrf_lapack_test sgetrf_lapack_test.cpp)
    target_include_directories(sgetrf_lapack_test PRIVATE
        "${CMAKE_SOURCE_DIR}/include"
        "${CMAKE_SOURCE_DIR}/tests/utils"
        "$ENV{LINUX_INCLUDE_PATH}"
    )
    # 框架库必须排在 ACL 运行库之前：它是对 ACL 函数有引用的静态库，
    # 排在后面时链接器无法再用前面的运行库解析这些引用。
    include("${CMAKE_SOURCE_DIR}/tests/common/framework/framework.cmake")
    solver_test_link_framework(sgetrf_lapack_test)
    target_link_libraries(sgetrf_lapack_test PRIVATE
        ${OPS_SOLVER}
        $ENV{EAGER_LIBRARY_PATH}/libascendcl.so
    )
    # 与同目录其他测试保持一致：残差检查依赖主机浮点计算的结果，关闭乘加融合和快速数学优化。
    target_compile_options(sgetrf_lapack_test PRIVATE -fno-fast-math -ffp-contract=off)
endif()
