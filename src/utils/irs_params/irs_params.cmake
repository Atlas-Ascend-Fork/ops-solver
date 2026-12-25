# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# All selected IRS parameter implementations are Host sources.
set(irs_sources ${ALL_SOLVER_SRC_FILES})
list(FILTER irs_sources INCLUDE REGEX "/irs_params_[a-z_]+/irs_params_[a-z_]+[.]cpp$")
set_source_files_properties(${irs_sources} PROPERTIES LANGUAGE CXX)
if(SOC_VERSION_LOWER MATCHES "^ascend950")
    set_property(SOURCE ${irs_sources} APPEND PROPERTY COMPILE_DEFINITIONS OPS_SOLVER_IRS_ASCEND950=1)
endif()
