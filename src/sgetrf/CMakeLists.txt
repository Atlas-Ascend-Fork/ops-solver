# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

if(NOT "arch35" IN_LIST SOC_ARCH_DIRS)
    return()
endif()

# Real LU uses the same register layout for factorization and its consumers.
target_compile_definitions(${OPS_SOLVER} PRIVATE REAL_LU_REGISTER_LAYOUT_950=1)
# Preserve subnormal pivots on arch35.
set_property(SOURCE
    "${CMAKE_CURRENT_LIST_DIR}/sgetrf_kernel.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/real_lu_blocked_kernel.cpp"
    APPEND PROPERTY COMPILE_OPTIONS --cce-ftz=false)
