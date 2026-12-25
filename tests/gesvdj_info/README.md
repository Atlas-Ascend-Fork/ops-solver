# Jacobi SVD 辅助接口测试

## 昇腾侧 UT 与设备测试

在仓库根目录运行 HostUT。pytest 用 g++ 编译实际实现，复用仓库的设备指针桩，不需要 CANN 或 NPU。

```bash
python3 -m pytest -q tests/gesvdj_info/ut
```

在 A5 环境加载 CANN 的 set_env.sh，按仓库说明配置 CMake（`-DSOC_VERSION=ascend950 -DSOLVER_OPS=gesvdj_info -DBUILD_TEST=ON -DTEST_NAMES=gesvdj_info`）。以下命令以 build 为构建目录，链接当前构建的 ops_solver，使用设备 0 验证七个接口。

```bash
cmake --build build --target gesvdj_info_test
ctest --test-dir build -L solver_gesvdj_info --output-on-failure
```

仓库统一入口会在构建后调用本目录的 `run_tests.sh`，从构建目录读取目标芯片，并通过 CTest 运行 `aclsolverDnGesvdjInfo`。

```bash
bash build.sh --soc=ascend950 --ops=gesvdj_info --run
```

已有构建目录时，可在仓库根目录执行 `bash tests/gesvdj_info/run_tests.sh build`。A5 上未注册测试或测试失败时脚本返回非零。其他受支持架构会打印 `[SKIP]` 并返回成功，顶层构建脚本会将此类跳过计入 Passed。请以 CTest 的实际执行记录确认设备测试结果。

## 测试范围

HostUT 分别检查创建、销毁、三个参数设置接口和两个查询接口，覆盖默认值、对象隔离、参数边界、空指针和输出保护。

A5 CTest 在设备 0 上创建真实句柄、流和设备内存，验证将设备地址误作句柄、配置对象或输出地址时的返回码。普通求解与批量求解的结果由测试写入内部对象，用于验证查询状态切换。测试不执行 SVD 计算。
