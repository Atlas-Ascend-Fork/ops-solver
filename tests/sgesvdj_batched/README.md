# SgesvdjBatched LAPACK一致性测试

## 概述

本目录包含`aclsolverDnSgesvdjBatched`与`aclsolverDnSgesvdjBatched_bufferSize`的GoogleTest一致性测试`sgesvdj_batched_lapack_test`，基于仓库C++测试基础库（`tests/common/framework`）链接系统LAPACK的`sgesvd`作为逐批参考实现，在真实ACL设备（NPU）上验证连续存储的批量Jacobi SVD。

## 支持的产品

- Ascend 950PR（`SOLVER_TEST_ARCH=arch35`，例如`--soc=ascend950`）。非`arch35`构建在CMake配置阶段打印skip告警并跳过本目录测试。

## 目录结构

```text
sgesvdj_batched/
├── CMakeLists.txt
├── README.md
└── sgesvdj_batched_lapack_test.cpp
```

数值用例位于`tests/common/gesvdj_batched_test.h`，接口契约和扩展用例分别位于`gesvdj_contract_test.h`和`gesvdj_extended_test.h`。这些用例共用同目录下的`gesvdj_lapack_test.h`和`framework/include/solver_test/svd_checks.h`。

## 覆盖内容

- 用 `--gtest_filter='*subnormal_*'` 检查 FP32 最小非规格化数、秩一矩阵、7 至 9 列的分界尺寸和极小随机输入。验证奇异值、向量正交性及重构误差。
- 用 `--gtest_filter='*fused_*'` 检查 256、257、259 和 513 个小矩阵的融合计算，覆盖尾批、跨轮复用、零列补齐和排序开关。
- 用 `--gtest_filter='*reuse_*:*parallel_*'` 检查 33 和 65 个矩阵跨轮复用、宽矩阵、填充、排序开关、仅奇异值模式、零矩阵和亏秩矩阵。
- 通过`--gtest_filter='L1/*'`回放128条组合用例。编号除以16的商对应形状组，余数从低位到高位选择jobz、sortEig、padding和输入类型。随机种子由实际维度和批次下标确定。
- `*Contract.InvalidArguments`覆盖参数序号、设备指针对齐、分配不足和重叠保护。`*Contract.EmptyMatrices`检查空矩阵，`*Contract.ToleranceAndSweepLimit`检查给定容差下的停止行为。
- `[latency]`记录从求解接口调用到流同步完成的单次耗时，含Host校验和等待，不含内存分配、输入上传、结果下载及LAPACK计算。共享设备上的数值仅供参考。
- 固定种子随机精度测试覆盖32×32，批量为4、16、32。用`--gtest_filter='*large_*'`单独运行。`[accuracy]`输出最大奇异值绝对误差除以LAPACK最大奇异值（sigma）、相对Frobenius重构误差（recon）和U、V的列正交性最大元素误差。
- 连续stride与多batch：按文档约定`A+lda*n*k`、`S+min(m,n)*k`、`U+ldu*m*k`、`V+ldv*n*k`取每批矩阵，覆盖`m>n`、`m<n`、方阵、`batchSize=1/2/3/4/16/32/33/65`及`lda/ldu/ldv`填充。
- 全尺寸U/V：batched无econ模式，`jobz=V`时U为`m×m`、V为`n×n`，逐批检查U/V酉性（全部m列或n列）与`A = U_k·Σ·V_k^T`重构；`jobz=N`时U/V保持哨兵不变。
- `sortEig`开关：`sortEig=1`时逐批奇异值降序且与LAPACK一致；`sortEig=0`时保留Jacobi自然顺序（不强制降序），奇异值多重集仍与LAPACK一致且重构成立。
- 逐批`info`：正常求解逐批为0；`maxSweeps=0`下混合对角矩阵（`info=0`）与非对角随机矩阵（`info=min(m,n)+1`）逐批报告各自状态。
- `batchSize=0`：查询`lwork=0`，执行允许A/S/U/V/work/info全为`nullptr`并返回SUCCESS。
- 结果查询限制：batched执行（含`batchSize=0`）后，`GetResidual`/`GetSweeps`返回`ACLSOLVER_STATUS_NOT_SUPPORTED`；batched执行不同步stream，测试显式`Synchronize`后读取结果。

## 构建与运行

通过仓库统一脚本构建并运行（自动登记在`solver_test_framework_targets.txt`）：

```bash
bash build.sh --soc=ascend950 --ops=sgesvdj_batched --run
```

直接运行二进制时需先用source命令加载CANN的`set_env.sh`（或通过`LD_LIBRARY_PATH`提供`libascendcl.so`），并确保运行库能加载LAPACK依赖的`libgfortran`。在已配置好的构建目录中可单独构建并运行（设备号通过`NPU_DEVICE_ID`指定，默认0）：

```bash
cmake --build build --target sgesvdj_batched_lapack_test -j
source /path/to/ascend-toolkit/set_env.sh  # 按实际 CANN 安装路径调整
LD_LIBRARY_PATH=build:$LD_LIBRARY_PATH ./build/tests/sgesvdj_batched/sgesvdj_batched_lapack_test
```

测试依赖LAPACK/BLAS与GoogleTest；若系统未安装，可在CMake配置时传入`SOLVER_TEST_LAPACK_LIBRARY`、`SOLVER_TEST_BLAS_LIBRARY`、`SOLVER_TEST_GTEST_LIBRARY`、`SOLVER_TEST_GTEST_MAIN_LIBRARY`、`SOLVER_TEST_GTEST_INCLUDE_DIR`。
