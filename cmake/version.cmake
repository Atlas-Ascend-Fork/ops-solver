# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
# run 包与库版本定义（Single Source of Truth：同时用于 run 包、version.info 与 aclsolverGetProperty）
set(OPS_SOLVER_RUN_VERSION "9.0.0")

# 解析 X.Y.Z 整数前缀供 aclsolverGetProperty 返回 MAJOR / MINOR / PATCH
# 支持 "9.0.0" 或带后缀形式（如 "9.0.0.alpha001"、"9.0.0-rc1"），拒绝前导零及非三段数字前缀
if(OPS_SOLVER_RUN_VERSION MATCHES "^(0|[1-9][0-9]*)\\.(0|[1-9][0-9]*)\\.(0|[1-9][0-9]*)([.-].*)?$")
  set(OPS_SOLVER_VERSION_MAJOR "${CMAKE_MATCH_1}")
  set(OPS_SOLVER_VERSION_MINOR "${CMAKE_MATCH_2}")
  set(OPS_SOLVER_VERSION_PATCH "${CMAKE_MATCH_3}")
else()
  message(FATAL_ERROR "Invalid OPS_SOLVER_RUN_VERSION '${OPS_SOLVER_RUN_VERSION}': expected MAJOR.MINOR.PATCH")
endif()

# The public API returns each component as a signed 32-bit int.
foreach(component IN ITEMS MAJOR MINOR PATCH)
  set(part "${OPS_SOLVER_VERSION_${component}}")
  string(LENGTH "${part}" part_length)
  if(part_length GREATER 10 OR part GREATER 2147483647)
    message(FATAL_ERROR "Invalid OPS_SOLVER_RUN_VERSION '${OPS_SOLVER_RUN_VERSION}': ${component} exceeds INT_MAX")
  endif()
endforeach()
unset(part)
unset(part_length)

# Shared by the library and standalone tests that compile aclsolver_auxiliary.cpp.
set(OPS_SOLVER_VERSION_DEFINITIONS
    OPS_SOLVER_VERSION_MAJOR=${OPS_SOLVER_VERSION_MAJOR}
    OPS_SOLVER_VERSION_MINOR=${OPS_SOLVER_VERSION_MINOR}
    OPS_SOLVER_VERSION_PATCH=${OPS_SOLVER_VERSION_PATCH}
)
