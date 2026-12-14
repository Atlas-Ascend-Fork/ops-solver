# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

cmake_minimum_required(VERSION 3.16.0)

project(ops_solver VERSION 1.0.0)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ========= 基本配置 =========
if(NOT DEFINED SOC_VERSION OR SOC_VERSION STREQUAL "")
  set(SOC_VERSION ascend910b)
endif()
string(TOLOWER "${SOC_VERSION}" SOC_VERSION_LOWER)
# SOC_VERSION -> NPU_ARCH 映射（ascend910b->dav-2201, ascend950->dav-3510）
if(SOC_VERSION_LOWER MATCHES "^ascend910b")
  set(NPU_ARCH "dav-2201")
elseif(SOC_VERSION_LOWER MATCHES "^ascend910_93")
  set(NPU_ARCH "dav-2201")
elseif(SOC_VERSION_LOWER MATCHES "^ascend950")
  set(NPU_ARCH "dav-3510")
elseif(SOC_VERSION_LOWER MATCHES "^ascend310p")
  set(NPU_ARCH "dav-2002")
else()
  message(FATAL_ERROR "Unsupported SOC_VERSION: ${SOC_VERSION}. Supported: ascend910b*, ascend910_93*, ascend950*, ascend310p*")
endif()
message(STATUS "SOC_VERSION=${SOC_VERSION}, NPU_ARCH=${NPU_ARCH}")

# ========= SOC 架构目录配置 =========
# 根据 SOC 返回需要编译的架构目录列表
function(get_soc_arch_dirs soc_version arch_dirs)
  string(TOLOWER "${soc_version}" soc_lower)
  set(dirs "")

  if(soc_lower MATCHES "^ascend950")
    list(APPEND dirs "arch35")
  elseif(soc_lower MATCHES "^ascend310p")
    list(APPEND dirs "arch20")
  endif()
  # 其他 SOC 可以根据需要添加

  set(${arch_dirs} ${dirs} PARENT_SCOPE)
endfunction()

# 获取当前 SOC 对应的架构目录
get_soc_arch_dirs(${SOC_VERSION} SOC_ARCH_DIRS)
message(STATUS "SOC_ARCH_DIRS=${SOC_ARCH_DIRS}")

# 架构特定目录列表（全局定义）
set(ARCH_SPECIFIC_DIRS arch35 arch20 CACHE INTERNAL "Architecture specific directories")

# ========= 测试用架构标签 =========
# 冒烟/ST 按架构标签（arch22 / arch35 / arch20）而非芯片名分流：ascend910b 与
# ascend910_93 同为 dav-2201（arch22），算子支持 A2/A3 时二者行为一致；ascend950*
# 为 dav-3510（arch35）。避免 "ascend910" 与 "ascend910b" 混用造成支持面误读。
function(get_soc_arch_label soc_version out_label)
  string(TOLOWER "${soc_version}" soc_lower)
  if(soc_lower MATCHES "^ascend950")
    set(label "arch35")
  elseif(soc_lower MATCHES "^ascend910")
    set(label "arch22")
  elseif(soc_lower MATCHES "^ascend310p")
    set(label "arch20")
  else()
    set(label "")
  endif()
  set(${out_label} "${label}" PARENT_SCOPE)
endfunction()

get_soc_arch_label(${SOC_VERSION} SOLVER_TEST_ARCH)
set(SOLVER_TEST_ARCH "${SOLVER_TEST_ARCH}" CACHE INTERNAL "Architecture label of the current SoC")
message(STATUS "SOLVER_TEST_ARCH=${SOLVER_TEST_ARCH}")

# CANN 包路径：尊重显式 -D 传入（issue #304）；未指定时回退到环境变量，
# 两者皆空时保持为空并沿用 find_package(ASC) 的自动定位与报错路径
if(NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
    set(ASCEND_CANN_PACKAGE_PATH $ENV{ASCEND_HOME_PATH})
endif()
set(RUN_MODE "npu" CACHE STRING "run mode: npu")
if(NOT CMAKE_CONFIGURATION_TYPES AND CMAKE_BUILD_TYPE STREQUAL "")
  set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Build type Release/Debug" FORCE)
endif()
if(CMAKE_INSTALL_PREFIX_INITIALIZED_TO_DEFAULT)
  set(CMAKE_INSTALL_PREFIX "${CMAKE_CURRENT_LIST_DIR}/build_out" CACHE PATH "install path" FORCE)
endif()

# 外部传参
option(ENABLE_PACKAGE "Enable build package" OFF)

# ========= 构建动态库 =========
find_package(ASC REQUIRED)
# 安全编译要求：产物动态库禁止携带 RPATH/RUNPATH，不再向 ASC 目标注入 -Wl,-rpath。
set(CMAKE_SHARED_LIBRARY_RUNTIME_ASC_FLAG "")
set(CMAKE_SHARED_LIBRARY_RUNTIME_ASC_FLAG_SEP "")

# solver
set(ALL_SOLVER_SRC_FILES "")
set(OPS_SOLVER ops_solver)

add_subdirectory(src)

project(${OPS_SOLVER} LANGUAGES ASC CXX)

if(SOC_VERSION_LOWER MATCHES "^ascend950")
  list(FILTER ALL_SOLVER_SRC_FILES EXCLUDE REGEX "/cholesky/cholesky_unsupported.cpp$")
  # Pure SIMT has its own device link mode; keep it separate from SIMD/Cube code.
  list(FILTER ALL_SOLVER_SRC_FILES EXCLUDE REGEX "/cholesky/arch35/cholesky_simt.cpp$")
  add_library(cholesky_simt SHARED src/cholesky/arch35/cholesky_simt.cpp)
  set_source_files_properties(src/cholesky/arch35/cholesky_simt.cpp PROPERTIES LANGUAGE ASC)
  # 安全编译要求：产物不携带 RPATH/RUNPATH（原 $ORIGIN 注入会触发扫描告警）
  set_target_properties(cholesky_simt PROPERTIES LINKER_LANGUAGE ASC SKIP_BUILD_RPATH TRUE)
  target_include_directories(cholesky_simt PRIVATE ${CMAKE_CURRENT_LIST_DIR}/include ${ASCEND_CANN_PACKAGE_PATH}/include)
  # 安全编译：链接期加 BIND_NOW/RELRO 与 strip（-ftrapv 按需求变更不启用）。
  target_compile_options(cholesky_simt PRIVATE --npu-arch=${NPU_ARCH} --enable-simt -O2)
  target_link_options(cholesky_simt PRIVATE --npu-arch=${NPU_ARCH} --enable-simt
      -Wl,-z,relro -Wl,-z,now -Wl,-s)
  target_link_directories(cholesky_simt PRIVATE ${ASCEND_CANN_PACKAGE_PATH}/lib64)
  target_link_libraries(cholesky_simt PRIVATE ascendcl)
endif()

add_library(${OPS_SOLVER} SHARED ${ALL_SOLVER_SRC_FILES})
# 安全编译要求：产物不携带 RPATH/RUNPATH（原 $ORIGIN 注入会触发扫描告警），构建期同样不注入
set_target_properties(${OPS_SOLVER} PROPERTIES LINKER_LANGUAGE ASC SKIP_BUILD_RPATH TRUE)

set_source_files_properties(
    ${ALL_SOLVER_SRC_FILES}
    PROPERTIES LANGUAGE ASC
)

# Real LU accepts every finite FLOAT32 value, including subnormal pivots.
# The 950 compiler defaults to flushing these values to zero.
if(SOC_VERSION_LOWER MATCHES "^ascend950")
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
    target_compile_definitions(${OPS_SOLVER} PRIVATE
        REAL_LU_REGISTER_LAYOUT_950=1 REAL_LU_VF_STACK_BYTES=${REAL_LU_VF_STACK_BYTES})
    set_property(SOURCE
        src/sgetrf/sgetrf_kernel.cpp
        src/sgetrf/real_lu_blocked_kernel.cpp
        src/sgetri/sgetri_kernel.cpp
        src/sgetri/real_lu_blocked_inverse_kernel.cpp
        APPEND PROPERTY COMPILE_OPTIONS --cce-ftz=false
    )
    set_property(SOURCE src/sgetri/sgetri_kernel.cpp APPEND PROPERTY COMPILE_OPTIONS
        "-mllvm" "-cce-vf-stack-size=${REAL_LU_VF_STACK_BYTES}")
endif()

if(SOC_VERSION_LOWER MATCHES "^ascend950")
    set_source_files_properties(src/cpotrf/arch35/cholesky_kernels.cpp
        src/cpotrf/arch35/cholesky_factor.cpp
        src/cpotrf/arch35/cholesky_panel.cpp
        src/cpotrf/arch35/cholesky_native.cpp
        PROPERTIES COMPILE_OPTIONS "-O3;--cce-long-scbz=true")
    if(NOT DEFINED CANN_3RD_LIB_PATH)
        set(CANN_3RD_LIB_PATH "${CMAKE_BINARY_DIR}/third_party")
    endif()
    include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/third_party/catlass-fetch.cmake)
    target_link_libraries(${OPS_SOLVER} PRIVATE OPS_SOLVER::catlass)
    set_source_files_properties(src/cpotrf/arch35/cholesky_schur.cpp
        PROPERTIES COMPILE_OPTIONS "-O3")
endif()
set_source_files_properties(
    src/utils/aclsolver_auxiliary.cpp
    src/cholesky/arch35/cholesky_host.cpp
    src/cholesky/cholesky_unsupported.cpp
    PROPERTIES LANGUAGE CXX)

# CANN's public Ascend C layout moved the former Matmul headers under adv_api.
# Keep the existing include spellings local to this build so older SDKs still use
# their original headers and the compatibility files are never installed.
set(solver_asc_root "${ASCEND_CANN_PACKAGE_PATH}/asc")
set(solver_sdk_compat "${CMAKE_CURRENT_BINARY_DIR}/ascendc_compat")
set(solver_matmul_compat_enabled OFF)
if(EXISTS "${solver_asc_root}/include/adv_api/matmul/matmul.h")
    set(solver_matmul_compat_enabled ON)
    file(MAKE_DIRECTORY "${solver_sdk_compat}/lib/matrix/matmul" "${solver_sdk_compat}/lib/matmul")
    foreach(header IN ITEMS lib/matrix/matmul/matmul.h lib/matmul/matmul.h)
        file(GENERATE OUTPUT "${solver_sdk_compat}/${header}"
            CONTENT "#include <adv_api/matmul/matmul.h>\n")
    endforeach()
endif()
if(EXISTS "${solver_asc_root}/include/adv_api/matmul_intf.h")
    set(solver_matmul_compat_enabled ON)
    file(MAKE_DIRECTORY "${solver_sdk_compat}/lib")
    file(GENERATE OUTPUT "${solver_sdk_compat}/lib/matmul_intf.h"
        CONTENT "#include <adv_api/matmul_intf.h>\n")
endif()
if(solver_matmul_compat_enabled)
    target_include_directories(${OPS_SOLVER} PRIVATE
        "${solver_sdk_compat}" "${solver_asc_root}" "${solver_asc_root}/include")
endif()

target_include_directories(${OPS_SOLVER} BEFORE PRIVATE
    ${CMAKE_CURRENT_LIST_DIR}/include
    ${ASCEND_CANN_PACKAGE_PATH}/include
    ${ASCEND_CANN_PACKAGE_PATH}/pkg_inc/op_common/
    ${ASCEND_CANN_PACKAGE_PATH}/pkg_inc/base/
    ${ASCEND_CANN_PACKAGE_PATH}/pkg_inc/
)

target_compile_options(${OPS_SOLVER} PRIVATE
    $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=${NPU_ARCH}>
    $<$<COMPILE_LANGUAGE:ASC>:-iquote${CMAKE_CURRENT_LIST_DIR}/include>
)
target_link_options(${OPS_SOLVER} PRIVATE --npu-arch=${NPU_ARCH})

# ===== 安全编译选项（二进制安全扫描项：strip / no RPATH / BIND_NOW）=====
#  abort 语义，需经 -Xhost-start/-Xhost-end 仅转发给 host 编译；CXX 文件由 g++ 直接加。）
# BIND_NOW：-Wl,-z,now 使 GOT 重定位在启动时即完成绑定（配合 -Wl,-z,relro 为 Full RELRO）；
# strip：-Wl,-s 在链接期剥离符号表；RPATH/RUNPATH：见上方 SKIP_BUILD_RPATH，产物不携带。
target_link_options(${OPS_SOLVER} PRIVATE
    -Wl,-z,relro
    -Wl,-z,now
    -Wl,-s
)

if(SOC_VERSION_LOWER MATCHES "^ascend950")
  target_link_libraries(${OPS_SOLVER} PRIVATE cholesky_simt)
  set_source_files_properties(
    src/cholesky/arch35/cholesky_cube.cpp
    src/cholesky/arch35/cholesky_vector.cpp
    PROPERTIES COMPILE_OPTIONS "-O3")
endif()

# Load optional operator-local target configuration after creating the library.
# Source discovery and common compiler settings remain shared by all operators.
file(GLOB SOLVER_TARGET_CONFIGS CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/*/cmake/*.cmake")
foreach(config IN LISTS SOLVER_TARGET_CONFIGS)
  include("${config}")
endforeach()

# >>> CATLASS (QR series) >>>
# ========= 可选依赖：CATLASS（arch35 下 QR 系列算子的 GEMM 层）=========
# CATLASS 不随 CANN 发布，也不在本仓内，需显式提供仓根目录：
#   cmake ... -DCATLASS_HOME=/path/to/catlass
# 不提供时本仓其余算子照常构建；QR 系列（sgeqrf/sorgqr/sormqr/xlarft/sgels）
# 需要它，缺失时在这里直接报错，不要留到编译阶段才暴露成一堆找不到头文件。
set(CATLASS_HOME "" CACHE STRING "CATLASS repository root, required by arch35 QR kernels")
# 也接受环境变量，这样仓里自带的 build.sh（它不转发额外的 cmake 选项）可以直接用：
#   CATLASS_HOME=/path/to/catlass bash build.sh --ops=sgeqrf --soc=Ascend950PR_9579 --run
if(NOT CATLASS_HOME AND DEFINED ENV{CATLASS_HOME})
    set(CATLASS_HOME $ENV{CATLASS_HOME})
endif()
if(CATLASS_HOME)
    if(NOT EXISTS ${CATLASS_HOME}/include/catlass)
        message(FATAL_ERROR "CATLASS_HOME=${CATLASS_HOME} 下找不到 include/catlass")
    endif()
    # CATLASS 的头文件靠 **编译宏** CATLASS_ARCH 选 arch 实现（见 catlass/examples/CMakeLists.txt）。
    # 只给 --npu-arch 是不够的：缺这个宏时 tile_copy.hpp 里的 CopyGmToL1 等模板一个都不会被定义。
    string(REPLACE "dav-" "" CATLASS_ARCH "${NPU_ARCH}")
    message(STATUS "CATLASS_HOME=${CATLASS_HOME}, CATLASS_ARCH=${CATLASS_ARCH}")
    target_include_directories(${OPS_SOLVER} BEFORE PRIVATE ${CATLASS_HOME}/include)
    target_compile_definitions(${OPS_SOLVER} PRIVATE CATLASS_ARCH=${CATLASS_ARCH})
    target_compile_options(${OPS_SOLVER} PRIVATE
        $<$<COMPILE_LANGUAGE:ASC>:-iquote${CATLASS_HOME}/include>
        # 与 CATLASS 自带示例同口径的告警抑制，避免其头文件把构建刷满
        $<$<COMPILE_LANGUAGE:ASC>:-Wno-macro-redefined>
        $<$<COMPILE_LANGUAGE:ASC>:-Wno-ignored-attributes>
        $<$<COMPILE_LANGUAGE:ASC>:-Wno-unused-value>
    )
endif()
# <<< CATLASS (QR series) <<<
target_link_libraries(${OPS_SOLVER} PRIVATE
    tiling_api
    platform
    register
    ascendcl
)
target_link_directories(${OPS_SOLVER} PRIVATE ${ASCEND_CANN_PACKAGE_PATH}/lib64)

# ========= 安装规则（CPack 打包时放入 lib64 和 include） =========
install(TARGETS ${OPS_SOLVER}
    LIBRARY DESTINATION lib64
)
if(TARGET cholesky_simt)
  install(TARGETS cholesky_simt LIBRARY DESTINATION lib64)
endif()
install(FILES
    include/cann_ops_solver.h
    include/cann_ops_solver_common.h
    DESTINATION include
)

# ========= 构建测试程序 =========
option(BUILD_TEST "Build test programs" OFF)
if(BUILD_TEST)
    enable_testing()
    add_subdirectory(tests)
endif()

if(ENABLE_PACKAGE)
    include(cmake/package.cmake)
    add_dependencies(${OPS_SOLVER} gen_ops_solver_version_info)
    pack(${SOC_VERSION})
endif()
