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

include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/version.cmake)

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
option(BUILD_TEST "Build test programs" OFF)
set(SOLVER_OPS "" CACHE STRING "Operator directories or suites to build (semicolon-separated, empty for all)")
set(ALL_SOLVER_SRC_FILES "")
set(OPS_SOLVER ops_solver)

if(BUILD_TEST AND CMAKE_CONFIGURATION_TYPES)
  # Match the library search path used by build.sh and smoke_suite.sh.
  set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "$<1:${CMAKE_BINARY_DIR}>")
endif()
add_subdirectory(src)

project(${OPS_SOLVER} LANGUAGES ASC CXX)

add_library(${OPS_SOLVER} SHARED)
# 安全编译要求：产物不携带 RPATH/RUNPATH（原 $ORIGIN 注入会触发扫描告警），构建期同样不注入
set_target_properties(${OPS_SOLVER} PROPERTIES LINKER_LANGUAGE ASC SKIP_BUILD_RPATH TRUE)

set_source_files_properties(
    ${ALL_SOLVER_SRC_FILES}
    PROPERTIES LANGUAGE ASC
)

# Selected operators may override source properties or move files to a separate
# target. Attach the remaining sources only after these rules have run.
foreach(op_cmake IN LISTS SOLVER_TARGET_CONFIGS)
    include("${op_cmake}")
endforeach()
target_sources(${OPS_SOLVER} PRIVATE ${ALL_SOLVER_SRC_FILES})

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

# Keep the pinned dependency and optional header override behind the same gate.
if(SOLVER_NEEDS_CATLASS)
    if(NOT DEFINED CANN_3RD_LIB_PATH)
        set(CANN_3RD_LIB_PATH "${CMAKE_BINARY_DIR}/third_party")
    endif()
    include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/third_party/catlass-fetch.cmake)
    target_link_libraries(${OPS_SOLVER} PRIVATE OPS_SOLVER::catlass)

    set(CATLASS_HOME "" CACHE PATH "Optional CATLASS header override for arch35")
    if(NOT CATLASS_HOME AND DEFINED ENV{CATLASS_HOME})
        set(CATLASS_HOME "$ENV{CATLASS_HOME}")
    endif()
    if(CATLASS_HOME)
        if(NOT IS_DIRECTORY "${CATLASS_HOME}/include/catlass")
            message(FATAL_ERROR "CATLASS_HOME=${CATLASS_HOME} 下找不到 include/catlass")
        endif()
        # OPS_SOLVER::catlass already supplies the arch35 compile definition.
        target_include_directories(${OPS_SOLVER} BEFORE PRIVATE "${CATLASS_HOME}/include")
        target_compile_options(${OPS_SOLVER} PRIVATE
            "$<$<COMPILE_LANGUAGE:ASC>:-iquote${CATLASS_HOME}/include>"
            $<$<COMPILE_LANGUAGE:ASC>:-Wno-macro-redefined>
            $<$<COMPILE_LANGUAGE:ASC>:-Wno-ignored-attributes>
            $<$<COMPILE_LANGUAGE:ASC>:-Wno-unused-value>
        )
    endif()
endif()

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
install(FILES
    include/cann_ops_solver.h
    include/cann_ops_solver_common.h
    DESTINATION include
)

# ========= 构建测试程序 =========
if(BUILD_TEST)
    enable_testing()
    add_subdirectory(tests)
endif()

if(ENABLE_PACKAGE)
    include(cmake/package.cmake)
    add_dependencies(${OPS_SOLVER} gen_ops_solver_version_info)
    pack(${SOC_VERSION})
endif()
