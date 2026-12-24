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

set_source_files_properties("${CMAKE_CURRENT_LIST_DIR}/arch35/cholesky_kernels.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/arch35/cholesky_factor.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/arch35/cholesky_panel.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/arch35/cholesky_native.cpp"
    PROPERTIES COMPILE_OPTIONS "-O3;--cce-long-scbz=true")
set_source_files_properties("${CMAKE_CURRENT_LIST_DIR}/arch35/cholesky_schur.cpp"
    PROPERTIES COMPILE_OPTIONS "-O3")
