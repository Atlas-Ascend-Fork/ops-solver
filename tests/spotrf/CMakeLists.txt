# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

# A2/A3 legacy 接口（tests/spotrf/README.md「支持的产品」仅 Atlas A2/A3，
# 接口文档产品表 950 为 ×；950 的 Spotrf 接口由 tests/cholesky 覆盖）。
# 950 构建不生成测试。本算子是声明式套件（st/cases.json 的 requires_arch 为 arch22），
# --run 时 build.sh 先走公共 runner，按 requires_arch 跳过（退出码 0）计入 PASSED；
# configure WARNING 计入 SKIPPED 的约定只适用于没有 st/cases.json 的套件。
# spotrf 告警文案中的 skipping 仅指构建期门控（二进制不生成），文案形状是
# #351/#745 钉住的契约，不表示 --run 判定为 Skipped。
# 门控对齐消息与产品支持表（issue #742）：Atlas A2/A3 之外的 SoC（含 ascend310p）一律跳过，
# 此前只排除 ascend950，310p 上会照常配置并运行不受支持的测试。
if(SOLVER_TEST_ARCH AND NOT SOLVER_TEST_ARCH STREQUAL "arch22")
    message(WARNING "spotrf tests require Atlas A2/A3, skipping on ${SOC_VERSION_LOWER}")
    return()
endif()

add_executable(spotrf_test
    spotrf_test.cpp
)

target_include_directories(spotrf_test PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    $ENV{LINUX_INCLUDE_PATH}
)

target_link_libraries(spotrf_test PRIVATE
    ${OPS_SOLVER}
    $ENV{EAGER_LIBRARY_PATH}/libascendcl.so
)
