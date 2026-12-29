# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

# C++ 一致性测试基础库的构建入口。由测试目录 tests/<op>/CMakeLists.txt 通过 include() 引入：
#     include(${CMAKE_SOURCE_DIR}/tests/common/framework/framework.cmake)
#     add_executable(<op>_<name>_test <源文件>)
#     solver_test_link_framework(<op>_<name>_test)
# 有自己入口、只需要 LAPACK 参考实现而不登记为测试程序的，改用
#     solver_test_link_framework_lib(<程序名>)
#
# 基础库只链接到测试目标上，产品库不依赖它。本目录不作为独立的测试目录加入构建，
# 因此不会被 --ops 或冒烟选择脚本当做一个算子。
#
# solver_test_link_framework 会把测试程序登记到构建目录下的 solver_test_framework_targets.txt。
# build.sh --run 和 scripts/ci/smoke_suite.sh 读取这份清单并逐个运行其中的程序（退出码 0 即通过），
# 因此使用方不需要在脚本中登记。
include_guard(GLOBAL)

# 函数内部不能使用 CMAKE_CURRENT_LIST_DIR（它指向调用方所在的目录），在引入时先记下本目录。
# include_guard(GLOBAL) 使本文件每次配置只执行一遍，普通变量只在第一个引入它的目录里可见；
# 后续目录也要使用这两个变量，因此存为缓存变量。
set(SOLVER_TEST_FRAMEWORK_DIR "${CMAKE_CURRENT_LIST_DIR}" CACHE INTERNAL "Directory of the solver test framework")

# 使用基础库的测试程序清单，每行一个，格式为 <算子名>/<目标名>。每次配置时清空后重新生成。
set(SOLVER_TEST_FRAMEWORK_TARGETS_FILE "${CMAKE_BINARY_DIR}/solver_test_framework_targets.txt" CACHE INTERNAL
    "Test executables built with the solver test framework")
file(WRITE "${SOLVER_TEST_FRAMEWORK_TARGETS_FILE}" "")

# 查找 GoogleTest：优先使用系统中已编译好的库，其次从发行版提供的源码现场编译。
function(_solver_test_ensure_gtest)
    if(TARGET solver_test_gtest)
        return()
    endif()
    find_library(SOLVER_TEST_GTEST_LIBRARY NAMES gtest)
    find_library(SOLVER_TEST_GTEST_MAIN_LIBRARY NAMES gtest_main)
    find_path(SOLVER_TEST_GTEST_INCLUDE_DIR NAMES gtest/gtest.h)
    if(SOLVER_TEST_GTEST_LIBRARY AND SOLVER_TEST_GTEST_MAIN_LIBRARY AND SOLVER_TEST_GTEST_INCLUDE_DIR)
        add_library(solver_test_gtest STATIC IMPORTED GLOBAL)
        set_target_properties(solver_test_gtest PROPERTIES
            IMPORTED_LOCATION "${SOLVER_TEST_GTEST_LIBRARY}"
            INTERFACE_INCLUDE_DIRECTORIES "${SOLVER_TEST_GTEST_INCLUDE_DIR}")
        # gtest_main 提供测试程序的入口函数，测试代码不需要自己写 main。
        add_library(solver_test_gtest_main STATIC IMPORTED GLOBAL)
        set_target_properties(solver_test_gtest_main PROPERTIES
            IMPORTED_LOCATION "${SOLVER_TEST_GTEST_MAIN_LIBRARY}"
            INTERFACE_INCLUDE_DIRECTORIES "${SOLVER_TEST_GTEST_INCLUDE_DIR}")
        return()
    endif()
    # Debian/Ubuntu 的 libgtest-dev 只提供源码，位于 /usr/src/googletest。
    if(EXISTS "/usr/src/googletest/CMakeLists.txt")
        set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
        set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
        add_subdirectory("/usr/src/googletest" "${CMAKE_BINARY_DIR}/third_party/googletest" EXCLUDE_FROM_ALL)
        if(NOT TARGET gtest)
            message(FATAL_ERROR "GoogleTest sources under /usr/src/googletest did not provide the gtest target")
        endif()
        add_library(solver_test_gtest ALIAS gtest)
        add_library(solver_test_gtest_main ALIAS gtest_main)
        return()
    endif()
    message(FATAL_ERROR
        "GoogleTest was not found. Install it with 'apt-get install libgtest-dev' or pass "
        "-DSOLVER_TEST_GTEST_LIBRARY=<libgtest> -DSOLVER_TEST_GTEST_INCLUDE_DIR=<include dir>.")
endfunction()

# 查找 LAPACK（验收用的参考实现）和它依赖的 BLAS。基础库自己声明 Fortran 调用约定，
# 因此只需要库文件，不需要 LAPACKE 头文件。
function(_solver_test_ensure_lapack)
    if(TARGET solver_test_lapack)
        return()
    endif()
    find_library(SOLVER_TEST_LAPACK_LIBRARY NAMES lapack)
    find_library(SOLVER_TEST_BLAS_LIBRARY NAMES blas)
    if(NOT SOLVER_TEST_LAPACK_LIBRARY OR NOT SOLVER_TEST_BLAS_LIBRARY)
        message(FATAL_ERROR
            "LAPACK was not found; it is the reference implementation of the conformance tests. "
            "Install it with 'apt-get install -y libblas-dev liblapack-dev' or pass "
            "-DSOLVER_TEST_LAPACK_LIBRARY=<liblapack> -DSOLVER_TEST_BLAS_LIBRARY=<libblas>.")
    endif()
    add_library(solver_test_lapack UNKNOWN IMPORTED GLOBAL)
    set_target_properties(solver_test_lapack PROPERTIES
        IMPORTED_LOCATION "${SOLVER_TEST_LAPACK_LIBRARY}"
        INTERFACE_LINK_LIBRARIES "${SOLVER_TEST_BLAS_LIBRARY}")
    message(STATUS "solver_test: LAPACK library: ${SOLVER_TEST_LAPACK_LIBRARY}")
endfunction()

# 创建基础库目标（LAPACK 参考实现和设备环境封装），已存在时不重复创建。
# 两个链接入口都链接线程库：使用基础库的测试程序可以用多线程做主机侧的检查。
function(_solver_test_framework_target)
    if(TARGET solver_test_framework)
        return()
    endif()
    _solver_test_ensure_lapack()
    add_library(solver_test_framework STATIC
        "${SOLVER_TEST_FRAMEWORK_DIR}/src/lapack_reference.cpp"
        "${SOLVER_TEST_FRAMEWORK_DIR}/src/device.cpp")
    target_include_directories(solver_test_framework PUBLIC "${SOLVER_TEST_FRAMEWORK_DIR}/include")
    # 设备环境封装使用仓库对外头文件中的句柄和状态码定义。
    target_include_directories(solver_test_framework PUBLIC "${CMAKE_SOURCE_DIR}/include")
    target_compile_features(solver_test_framework PRIVATE cxx_std_17)
    find_package(Threads REQUIRED)
    target_link_libraries(solver_test_framework PUBLIC solver_test_lapack ${CMAKE_DL_LIBS} Threads::Threads)
    # 设备环境封装需要 ACL 头文件；路径与 tests/*/CMakeLists.txt 中的约定相同。
    if(ASCEND_CANN_PACKAGE_PATH AND "$ENV{LINUX_INCLUDE_PATH}" STREQUAL "")
        set(ENV{LINUX_INCLUDE_PATH} "${ASCEND_CANN_PACKAGE_PATH}/include")
    endif()
    target_include_directories(solver_test_framework PRIVATE "$ENV{LINUX_INCLUDE_PATH}")
endfunction()

# 把一致性测试基础库链接到 <target>：LAPACK 参考实现、残差检查、设备环境封装和 GoogleTest。
# <target> 需要自行链接被测的 ${OPS_SOLVER}。
function(solver_test_link_framework target)
    _solver_test_ensure_gtest()
    _solver_test_framework_target()
    # Threads::Threads 由基础库公开传递，其他测试目录无法直接引用首次查找时创建的局部目标。
    target_link_libraries(${target} PRIVATE solver_test_framework solver_test_gtest solver_test_gtest_main)
    # 登记到清单：构建脚本和冒烟脚本据此运行本程序。<算子名> 取自调用方所在的测试目录名。
    get_filename_component(_solver_test_op "${CMAKE_CURRENT_SOURCE_DIR}" NAME)
    file(APPEND "${SOLVER_TEST_FRAMEWORK_TARGETS_FILE}" "${_solver_test_op}/${target}\n")
endfunction()

# 把基础库链接到一个有自己入口的测试程序上（例如同时作为声明式冒烟套件入口的 <op>_test），
# 让它可以使用 LAPACK 参考实现。与 solver_test_link_framework 的区别：不链接 GoogleTest，
# 也不把程序登记到 solver_test_framework_targets.txt，构建脚本和冒烟脚本对它的处理方式不变。
function(solver_test_link_framework_lib target)
    _solver_test_framework_target()
    target_link_libraries(${target} PRIVATE solver_test_framework)
endfunction()
