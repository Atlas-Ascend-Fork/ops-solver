# SsyevjBatched

[English](README_en.md) · [接口与调用示例](../../docs/zh/syevj_batched.md) · [Jacobi 公共参数](../utils/jacobi/README.md)

在 Ascend 950 上批量求解同阶 FP32 实对称矩阵的特征值和可选的特征向量。[批量入口](arch35/ssyevj_batched_host.cpp)与 [Ssyevj](../syevj/README.md) 共用 [Host 参数检查、工作区规划](../syevj/arch35/ssyevj_host.cpp)和[设备内核](../syevj/arch35/ssyevj_kernel.cpp)。按需构建 `syevj_batched` 时会自动引入 `syevj`。

## 批量调度

当 `n` 和 `batchSize` 均大于 0 时，每次成功调用只在绑定流上下发一次计算内核。工作区查询与计算使用相同的调度方案。

- 1～32 阶时，每个向量核在统一缓冲区（UB）内独立求解一个矩阵，再按已启动的核数跨步处理下一项。工作区为每个矩阵保留 4 个 float。
- 33～64 阶且批量大于 1 时，求特征向量时 46 阶以内、仅求特征值时 54 阶以内优先使用 UB。若矩阵个数超过可用混合块数，33～64 阶均使用 UB。批量为 1 时沿用单矩阵分块算法。
- 混合核在设备端分轮处理整批矩阵，每组用分块 Jacobi 算法求解一个矩阵。Host [按整批工作量选择每轮的矩阵数](../syevj/arch35/ssyevj_tiling_data.h)，分别规划完整轮和尾轮，取两者所需混合块数的最大值作为启动的 `blockDim`。每个混合块提供 1 个 Cube 核和 2 个向量核。处理 `k` 个矩阵的一轮最多使用 `k × ceil(n / 32)²` 个混合块。两类核分别均分给各组，余核依次分给前几组。
- 每个 Jacobi 阶段都需要核间同步，耗时受最慢的组影响。Host 根据每组至少能分到的向量核数和 Cube 核数，估算对角面板处理遍数、非对角块更新数和可选的特征向量更新数，再累计所有轮次的代价。候选分组数不超过可用混合块数。各组独立缩放和判断收敛，已结束的组和未分配任务的核仍参与同步。
- 在有 28 个混合块的设备上，320 阶、批量为 12 时分成 3 轮，每轮 4 个矩阵，每个矩阵分到 7 个 Cube 核和 14 个向量核。129 阶、批量为 11 时，每个矩阵有 5 个面板，56 个向量核可分成一组 6 核和十组 5 核，28 个 Cube 核分成六组 3 核和五组 2 核，整批一轮完成。
- 混合核通常为每个矩阵预留一份[单矩阵工作区](../../docs/zh/syevj.md#调用约定)。若整批所需的 float 元素数超过 `INT_MAX`，则仅分配一轮的工作区，在设备端同步后复用。轮次之间无需 Host 同步或回读。
- 输出时，开启排序按特征值的升序排名写入特征值与向量列，重根按原列号区分。关闭排序时直接使用原列号。Host 成功下发后调用 `RecordBatched()`，即使只有一个矩阵也会清除上一次单矩阵的查询结果。

## 测试

在仓库根目录运行。设备测试需要[配置 CANN 并安装 GoogleTest、LAPACK 和 BLAS](../../docs/zh/install/quick_install.md)。

```bash
python3 -m pytest -q tests/syevj_batched/ut
NPU_DEVICE_ID=0 bash build.sh --soc=ascend950 --ops=syevj_batched --run
```

[设备测试](../../tests/syevj_batched/syevj_batched_test.cpp)逐矩阵与 LAPACK DSYEV 对比，沿用[单矩阵精度判据](../../docs/zh/syevj.md#精度与测试)。测试覆盖上下三角、非紧凑列跨度、两种排序设置、重复特征值和极端量级。3 阶和 31 阶各用 257 个矩阵、64 阶用 65 个矩阵检查 UB 复用。65 阶用 31 个矩阵检查多轮分组、尾轮处理及四个缓冲区两端的保护值。96、129 和 320 阶分别检查每核处理多个面板、两类核独立分组和整批均分。边界用例覆盖参数错误、空批次、工作区不足、查询状态和同一批次中部分矩阵未收敛。
