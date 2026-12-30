# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# The generic source scan also finds the non-950 ABI stubs.
if("arch35" IN_LIST SOC_ARCH_DIRS)
    list(REMOVE_ITEM ALL_SOLVER_SRC_FILES "${CMAKE_CURRENT_LIST_DIR}/xhetrs_unsupported.cpp")
    set_source_files_properties("${CMAKE_CURRENT_LIST_DIR}/arch35/xhetrs_host.cpp" PROPERTIES LANGUAGE CXX)
    # Optimize the FP64 Host solve without relaxing floating-point semantics.
    set_property(SOURCE "${CMAKE_CURRENT_LIST_DIR}/arch35/xhetrs_host.cpp" APPEND PROPERTY COMPILE_OPTIONS
        "$<$<CONFIG:Release>:-O3>" "-ffp-contract=off")
    find_package(Threads REQUIRED)
    target_link_libraries(${OPS_SOLVER} PRIVATE Threads::Threads)
else()
    set_source_files_properties("${CMAKE_CURRENT_LIST_DIR}/xhetrs_unsupported.cpp" PROPERTIES LANGUAGE CXX)
endif()
