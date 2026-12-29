# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

set_source_files_properties("${CMAKE_CURRENT_LIST_DIR}/irs_infos.cpp" PROPERTIES LANGUAGE CXX)
if(SOC_VERSION_LOWER MATCHES "^ascend950")
    set_property(SOURCE "${CMAKE_CURRENT_LIST_DIR}/irs_infos.cpp" APPEND
        PROPERTY COMPILE_DEFINITIONS OPS_SOLVER_IRS_ASCEND950=1)
endif()
