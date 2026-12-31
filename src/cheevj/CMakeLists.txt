# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# The legacy aclsolverCheevj Host API in arch22 builds on every SoC via
# the common source scan. Only the Device API in arch35 is SoC-specific.
if("arch35" IN_LIST SOC_ARCH_DIRS)
    set_source_files_properties("${CMAKE_CURRENT_LIST_DIR}/arch35/cheevj_host.cpp" PROPERTIES LANGUAGE CXX)
    # Preserve subnormal inputs when computing the scaled Frobenius norm.
    set_property(SOURCE "${CMAKE_CURRENT_LIST_DIR}/arch35/cheevj_kernel.cpp"
        APPEND PROPERTY COMPILE_OPTIONS --cce-ftz=false)
endif()
