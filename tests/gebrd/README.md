# 双对角约化、因子生成和步长批量 SVD

`gebrd` 组覆盖实数和复数单精度的 6 个计算接口及对应的 6 个工作区查询。计算使用 Ascend 950 的 Ascend C 内核。其他架构保留 ABI 并返回架构不匹配。双对角约化和生成因子不需要额外工作区，批量 SVD 按查询值分配设备工作区。

接口说明见 [gebrd](../../docs/zh/gebrd.md)、[orgbr/ungbr](../../docs/zh/orgbr.md) 和 [gesvdaStridedBatched](../../docs/zh/gesvda_strided_batched.md)。

加载 CANN 环境后，在仓库根目录运行。UT 使用 CANN 头文件和 Runtime 桩，ST 需要设备、NumPy 和 pytest。

```bash
python3 -m pytest -q tests/gebrd/ut
cmake -S . -B build -DSOC_VERSION=ascend950 -DASCEND_CANN_PACKAGE_PATH="$ASCEND_HOME_PATH" -DSOLVER_OPS=gebrd -DBUILD_TEST=ON -DTEST_NAMES=gebrd
cmake --build build -j6
DEVICE_ID=0 ctest --test-dir build -R gebrd_st --output-on-failure
```

## 测试覆盖

Host UT 共 230 条。以合法调用为基线逐项破坏维度、side、jobz、rank、前导维、批次、步长、指针或工作区参数，检查返回码和整段缓冲区哨兵。另测空矩阵、零批次、工作区 INT_MAX 边界、64 位步长溢出及获取流、流同步、回写 info 失败。未绑定流时，六个计算接口均返回 INVALID_VALUE，不下发内核。启动桩逐项检查流、缓冲区地址、维度、模式、64 位步长和调用次数，并模拟内核启动失败和批量残差回读。

设备 ST 共 2240 条。沿用 gesvdj 的组合编号，每条数值测试先查询工作区，再执行计算。双对角链路在同一用例内分别生成 Q 和 Pᴴ。

| 分组 | 条数 | 内容 |
|---|---:|---|
| L0 | 122 | 空矩阵、零批次、最小矩阵、零反射、零矩阵、亏秩、重根、负对角、乱序谱、1e-25 小奇异值、整体缩放 1e-18 和 1e18、15/16/17 列面板、高瘦及宽短面板、7/8/9/33 列单批次 Jacobi 切换、33/65 批次跨核复用、GM 多核并行、33 批次 GM 工作区复用和旧容量回退、32/33/96/97 列截断精度修正、128 KiB UB 容量边界 |
| L1 | 2054 | 实数与复数两种类型 × 两条计算链路 × 8 类形状 × 64 种选项组合，另有 6 条空输入 |
| large | 32 | 64、128、256 阶方阵和 256×64、512×64、1024×32、2048×32、4096×16 |
| L2 | 32 | 工作区查询误传设备地址、缺输出、负工作区、缺 info、工作区不足、别名、未对齐和 info 重叠，检查未写入 |

每个算子有 513 个 L1 测试。双对角约化与因子生成共享重构用例，统计总数时只计算一次。非空用例编号为形状组号乘 64 加掩码。种子由 199、矩阵维度和批次下标决定。

| 链路 | 形状组（按编号排序） | 离散因子 |
| --- | --- | --- |
| 双对角约化与生成 | 方阵、略高、略宽、单行、单列、32 行、32 列、宽矩阵 | 完整或精简 Q 和 Pᴴ、列填充 0 到 3、随机或对角或缩放输入 |
| 步长批量 SVD | 方阵、略高、两倍行数、单列、31 行、32 行、33 行、65 行 | 向量模式、全秩或截断、列填充、批次间隔、随机或对角输入、是否回读残差、批次数 1/2/3/4/16/32 |

导出器基于独立声明的离散域枚举合法二元组，排除单列输入截断到更低正秩的组合。分别核对 148 和 275 个二元组。形状组内的具体维度、未启用向量的占位参数和连续数值不作为独立组合因子。容量统计按数值用例的源矩阵 A 计算，包含填充和批次间隔。当前样本均小于 100 MiB，未做大容量压力测试。单核 Jacobi 的耗时随列数平方和扫描次数增长，大矩阵专项沿用同族的固定尺寸。

逐列检查填充、批次间隔、未修改输入和每批 info。用 QBPᴴ 重构、正交性和 NumPy 双精度 SVD 参考验证，重根不直接比较向量。误差按参考 Frobenius 范数归一化，零参考使用绝对误差。单精度阈值取 2e-5，小奇异值另按元素检查且绝对容差为零。

可单独复跑一组或一个编号。使用 -s 输出 sigma、orth 和 recon 的误差。

```bash
DEVICE_ID=0 OPENBLAS_NUM_THREADS=1 python3 -m pytest -qs tests/gebrd/st/check_gebrd.py -k 'L1_042'
```

## 清单、覆盖率和耗时

在仓库根目录执行。导出器另需 PyYAML，通过 pytest 收集生成每个算子的 L0、L1、L2、large 分级 CSV 和 YAML 报告。CSV 中的 nodeid 可以直接传给 pytest。二元组合或定向输入缺失会使导出失败。

```bash
python3 tests/gebrd/st/export_cases.py build/gebrd-cases
printf 'case,api,elapsed_ns\n' > build/gebrd-times.csv
SOLVER_TIMINGS="$PWD/build/gebrd-times.csv" DEVICE_ID=0 OPENBLAS_NUM_THREADS=1 \
    python3 -m pytest -q tests/gebrd/st/check_gebrd.py --junitxml=build/gebrd-results.xml
```

可选的耗时记录覆盖非空数值用例。每次计算前同步句柄流，从调用入口计时到调用后同步完成，包含 Host 校验、启动和可选的残差回读，排除输入生成及 NumPy 参考计算。每个重构用例记录一次约化及两次因子生成。
