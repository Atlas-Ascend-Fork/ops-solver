# Sgesvdj LAPACK一致性测试

## 概述

本目录包含`aclsolverDnSgesvdj`与`aclsolverDnSgesvdj_bufferSize`的GoogleTest一致性测试`sgesvdj_lapack_test`，基于仓库C++测试基础库（`tests/common/framework`）链接系统LAPACK的`sgesvd`作为参考实现，直接调用真实ACL设备接口（NPU）执行并校验结果。

## 支持的产品

- Ascend 950PR（`SOLVER_TEST_ARCH=arch35`，例如`--soc=ascend950`）。非`arch35`构建在CMake配置阶段打印skip告警并跳过本目录测试。

## 目录结构

```text
sgesvdj/
├── CMakeLists.txt
├── README.md
├── ut/
└── sgesvdj_lapack_test.cpp
```

数值用例位于`tests/common/gesvdj_single_test.h`，接口契约和扩展用例分别位于`gesvdj_contract_test.h`和`gesvdj_extended_test.h`。这些用例共用同目录下的`gesvdj_lapack_test.h`和`framework/include/solver_test/svd_checks.h`。

## 覆盖内容

- 用 `--gtest_filter='*parallel_*'` 检查奇数列配对、超过 16 对列的分轮处理、仅奇异值模式、零矩阵和亏秩矩阵。
- 通过`--gtest_filter='L1/*'`回放128条组合用例。编号除以16的商对应形状组，余数从低位到高位选择jobz、econ、padding和输入类型。随机种子由实际维度确定。
- `*Contract.InvalidArguments`覆盖参数序号、设备指针对齐、分配不足和重叠保护。`*Contract.EmptyMatrices`检查空矩阵，`*Contract.ToleranceAndSweepLimit`检查给定容差下的停止行为。
- `[latency]`记录从求解接口调用到流同步完成的单次耗时，含Host校验和等待，不含内存分配、输入上传、结果下载及LAPACK计算。共享设备上的数值仅供参考。
- 用 `--gtest_filter='*subnormal_*'` 检查 FP32 最小非规格化数、秩一矩阵、7 至 9 列的分界尺寸和极小随机输入。验证奇异值、向量正交性及重构误差。
- 用 `--gtest_filter='*grid_*:*tall_*'` 检查多核奇数列配对、高瘦矩阵及其共轭转置、带填充的输入输出和亏秩回退。
- 固定种子随机精度测试覆盖64、128、256阶方阵，以及256×64、512×64、1024×32、2048×32、4096×16等长宽矩阵。用`--gtest_filter='*large_*'`单独运行。`[accuracy]`输出最大奇异值绝对误差除以LAPACK最大奇异值（sigma）、相对Frobenius重构误差（recon）和U、V的列正交性最大元素误差。
- 形状与参数：`m>n`（6×3、7×4、5×3）、`m<n`（3×6、5×7、3×5）、方阵（4×4、8×8）、向量边（1×1、1×5、5×1）；`jobz=N/V`；`econ=0/1`；`lda/ldu/ldv` padding。
- 数值与结构判据：奇异值与LAPACK降序奇异值一致；`jobz=V`时`A = U·Σ·V^T`重构残差、U/V（全尺寸或econ）酉性/半酉性；返回的是V（而非VT）。
- 缓冲区保护：A/U/V的leading dimension padding与econ未输出的尾部列保持输入哨兵不变；`jobz=N`时U/V不被修改，且允许传`nullptr`。
- 状态与结果查询：收敛时`info=0`；`GetResidual`/`GetSweeps`初始返回0，求解后返回有限残差与合法sweeps；`maxSweeps=0`时返回SUCCESS且`info=min(m,n)+1`（sweeps=0）。
- 特殊输入：零矩阵、亏秩矩阵；工作区查询允许`A/S/U/V=nullptr`且不要求句柄已绑定stream。

## 构建与运行

通过仓库统一脚本构建并运行（自动登记在`solver_test_framework_targets.txt`）：

```bash
bash build.sh --soc=ascend950 --ops=sgesvdj --run
```

直接运行二进制时需先用source命令加载CANN的`set_env.sh`（或通过`LD_LIBRARY_PATH`提供`libascendcl.so`），并确保运行库能加载LAPACK依赖的`libgfortran`。在已配置好的构建目录中可单独构建并运行（设备号通过`NPU_DEVICE_ID`指定，默认0）：

```bash
cmake --build build --target sgesvdj_lapack_test -j
source /path/to/ascend-toolkit/set_env.sh  # 按实际 CANN 安装路径调整
LD_LIBRARY_PATH=build:$LD_LIBRARY_PATH ./build/tests/sgesvdj/sgesvdj_lapack_test
```

测试依赖LAPACK/BLAS与GoogleTest；若系统未安装，可在CMake配置时传入`SOLVER_TEST_LAPACK_LIBRARY`、`SOLVER_TEST_BLAS_LIBRARY`、`SOLVER_TEST_GTEST_LIBRARY`、`SOLVER_TEST_GTEST_MAIN_LIBRARY`、`SOLVER_TEST_GTEST_INCLUDE_DIR`。

## Host单元测试

加载CANN环境后，在仓库根目录运行`python3 -m pytest -q tests/sgesvdj/ut tests/gesvdj_info/ut`。工作区测试使用g++和CANN头文件，不需要设备。
