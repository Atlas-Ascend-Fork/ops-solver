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

# CANN 9.0 cannot dynamically index VF register arrays. Generate the small
# straight-line variants in the build tree instead of storing expanded code.
find_package(Python3 REQUIRED COMPONENTS Interpreter)
set(REAL_LU_VF_DIR "${CMAKE_CURRENT_BINARY_DIR}/real_lu_generated")
set(REAL_LU_VF_HEADER "${REAL_LU_VF_DIR}/real_lu_fixed_vf.hpp")
add_custom_command(OUTPUT "${REAL_LU_VF_HEADER}"
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/scripts/generate_real_lu_fixed_vf.py"
            --output "${REAL_LU_VF_HEADER}"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/scripts/generate_real_lu_fixed_vf.py"
    VERBATIM)
add_custom_target(real_lu_fixed_vf DEPENDS "${REAL_LU_VF_HEADER}")
add_dependencies(${OPS_SOLVER} real_lu_fixed_vf)
target_include_directories(${OPS_SOLVER} PRIVATE "${REAL_LU_VF_DIR}")
set(REAL_LU_VF_STACK_BYTES 16384)
target_compile_definitions(${OPS_SOLVER} PRIVATE REAL_LU_VF_STACK_BYTES=${REAL_LU_VF_STACK_BYTES})
set_property(SOURCE "${CMAKE_CURRENT_LIST_DIR}/sgetri_kernel.cpp" APPEND PROPERTY COMPILE_OPTIONS
    "-mllvm" "-cce-vf-stack-size=${REAL_LU_VF_STACK_BYTES}")
set_property(SOURCE
    "${CMAKE_CURRENT_LIST_DIR}/sgetri_kernel.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/real_lu_blocked_inverse_kernel.cpp"
    APPEND PROPERTY COMPILE_OPTIONS --cce-ftz=false)
