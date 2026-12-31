# Cheevj validation

## Ascend 950（A5）Device 接口

[aclsolverDnCheevj 和工作区查询](../../docs/zh/dn_cheevj.md)使用 [A5 测试程序](arch35/cheevj_lapack_test.cpp)。配置 CANN、GoogleTest、LAPACK 和 BLAS 后在仓库根目录执行。

```bash
NPU_DEVICE_ID=0 bash build.sh --soc=ascend950 --ops=cheevj --run
ctest --test-dir build -R '^cheevj_lapack$' --output-on-failure
```

测试以双精度 ZHEEV 为参考，验证上下三角、复数相位、列填充、重复特征值、重构和酉性，也检查工作区、参数编号、容差、扫描上限和结果查询。2049 阶用例比较两种模式下的全部特征值，抽查三对特征值和特征向量的残差。

GoogleTest 启动时从源码目录读取[单矩阵用例表](arch35/cheevj_test.csv)或[批量用例表](../cheevj_batched/cheevj_batched_test.csv)。每行按唯一的 `case_name` 注册一个测试，同时验证 `VECTOR` 和 `NOVECTOR`。修改 CSV 后直接重跑即可，矩阵由测试程序生成。

- `matrix_type`、`uplo` 和 `n` 分别指定矩阵类型、存储三角和阶数。`DENSE` 和 `CLUSTERED` 的随机分量乘以 $2^{\text{scale\_exponent}}$，其余类型的 `scale_exponent` 填 0。
- 批量表用 `batch_size` 指定矩阵个数，用 `sort_eig` 控制升序排序（1 开启，0 关闭）。`MIXED_SCALE` 在同一批次内放入不同尺度的矩阵，检查各矩阵的结果是否相互独立。

构建后可按名称单独运行一行用例。

```bash
NPU_DEVICE_ID=0 LD_LIBRARY_PATH="build${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
    ./build/tests/cheevj/cheevj_test --gtest_filter='Cases/CheevjLapack.MatchesLapackReference/dense_lower_33'
```

## Atlas A2/A3 旧接口

本目录包含 `aclsolverCheevj` 的调用样例、API 契约测试和性能测试程序。
测试应在已配置 CANN 9.0.0 的 Ascend 机器上执行。

## 支持的产品

- Atlas A2 训练系列产品/Atlas A2 推理系列产品
- Atlas A3 训练系列产品/Atlas A3 推理系列产品（开发中；测试门控按 `ascend910` 前缀保留构建，产品支持状态以接口文档为准）

（详见 [接口说明](../../docs/zh/cheevj.md) 的产品支持情况）


> **运行前提**：测试二进制须以**仓库根目录**为当前目录执行（binary 以 `./tests/cheevj/assets/data/...` 相对路径读写数据文件，由声明式冒烟框架 `tests/common/solver_smoke/runner.py` 生成与比对）。

> **确定性**：`st/cases.json` 声明 11 个用例（`n`/`jobz`/`uplo`/`matrix_kind` 的组合），`st/golden.py` 逐字节复现存量 `gen_data.py` 的九种 Hermitian 构造器，固定种子 42（用例可用 `seed` 键覆盖）；同参数组合下输入与参考谱逐字节可复现。

## Build

```bash
source /path/to/cann/set_env.sh
bash build.sh --ops=cheevj --soc=ascend910b
```

`build.sh` 沿用仓库统一的 `Release` 构建类型。需要调试代码生成时，应在独立构建
目录显式传入 `-DCMAKE_BUILD_TYPE=Debug`，不要修改仓库顶层构建配置。

## Implementation layout

`src/cheevj/arch22/` 实现各 SoC 共用的 `aclsolverCheevj` Host 接口。
Ascend 950 的 Device 接口位于 `src/cheevj/arch35/`。以下文件均位于 `arch22/`。

- `cheevj_host.cpp`：公共 API、参数检查、workspace 和后端选择；
- `cheevj_kernel.cpp`：通用路径和 `512/1024/2048` 固定 shape 的全部设备入口与调度。

固定 shape 共用 prepare、panel、HER2K、finalize 和 eigensolver 设备入口。
Householder、特征向量组装和三对角向量实现分别按算法职责收进一个私有头文件，
`512/1024/2048` 是文件内分支，不再作为独立文件。各阶段不能合成一次物理 launch，
因为 AIV/AIC 任务类型、block 数和全局同步边界不同。

## API contract gate

```bash
LD_LIBRARY_PATH=build${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH} \
  ./build/tests/cheevj/cheevj_contract_test 0
```

契约门禁覆盖非法参数、`n=0`、`n=2049` 无人工上限、strided `lda`、U/L 三角隔离、N/V
一致性、N 模式输入不变，以及 V 模式残差和正交性。

## Correctness test

正确性冒烟已迁入声明式框架：`st/cases.json` 声明用例矩阵，`st/golden.py` 生成输入与
CPU 参考谱，`tests/common/solver_smoke/runner.py` 负责生成、执行 `cheevj_test` 并按
`eigen_residual` 策略比对 `assets/data/output/` 的产物。仓库统一构建入口一条命令完成：

```bash
bash build.sh --ops=cheevj --soc=ascend910b --run
```

也可在**仓库根目录**下手动执行声明套件（先按 A2/A3 构建）：

```bash
python3 tests/common/solver_smoke/runner.py --op cheevj --build build --soc ascend910b
```

runner 逐用例把输入写入 `assets/data/input/`（`A_gm.bin`，行主序、只保留声明三角；
`cheevj_test.cpp` 读入后做存储序置换，接口仍以列主序消费同一 Hermitian 三角），以
`cheevj_test <device> <n> <jobz> <uplo>` 调用二进制，再由 `compare.eigen_residual`
读取 `output/W_gm.bin` 与（`jobz=V` 时）`output/V_gm.bin` 完成判定。非 A2/A3 时
`st/cases.json` 的 `requires_arch` 门控使 runner 输出 `skipped` 并以 0 退出。

`eigen_residual` 的判定容差（`tests/common/solver_smoke/cases.py` 的
`DEFAULT_ACCURACY["float32"]["eigen_residual"]`，与 `compare.py` 实现逐一对应，调整口径时同步更新本表）：

| 键 | 值 | 判定对象 |
|---|---|---|
| `eigen_atol` / `eigen_rtol` | 5e-3 | 特征值 vs golden：`\|W − golden\| <= eigen_atol · min(1, max\|golden\|) + eigen_rtol · \|golden\|`（绝对容差随特征值整体量级缩放，#852） |
| `sort_atol` | 1e-5 | 输出特征值升序（相邻允许回退量 `diff(W) >= −sort_atol`） |
| `residual_tol` | 1e-2 | `\|\|A@V − V·diag(W)\|\|_F / \|\|A\|\|_F`（仅零矩阵回落到 1，#852） |
| `ortho_tol` | 1e-2 | 特征向量正交性误差 `max\|VᴴV − I\|`（全阶数精确计算，按列块分块，#780） |

`jobz=N` 的用例不声明特征向量 aux，只执行前两判据；`jobz=V` 执行全部四判据。残差与
正交性在 complex128 下计算，非有限特征值、非实（虚部非零）特征值或非有限基直接判负
（零虚部的复数存储仍可用）。特征向量不做逐元素 golden
比对——复数特征向量在简并子空间内相位不唯一，由后向判据覆盖。声明的 `matrix_kind`
（random_hermitian/diagonal/identity/circulant/sparse_2x2/repeated/clustered/tiny/cross_scale）
由 `compare.apply_hermitian` 逐条核验结构后才走快速路径，防止用结构声明掩盖错误基。

## Symbol and loader checks

```bash
nm -D -C build/libops_solver.so | grep 'aclsolverCheevj('
ldd -r build/libops_solver.so
```

`nm` 必须找到公开符号，`ldd -r` 不得报告缺失依赖或未定义符号。

## Performance gate

性能测试应使用已经通过正确性测试的同一构建产物。以下命令采用同进程 public API、
预热 2 次、记录 7 次并输出中位数。声明套件只覆盖冒烟规模（`n <= 16`），大阶数输入用
`st/golden.py` 的手动入口生成（落盘 `assets/data/`，语义同存量 `gen_data.py`）：

```bash
python3 tests/cheevj/st/golden.py 2048 N U 42 random_hermitian
LD_LIBRARY_PATH=build${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH} \
  ./build/tests/cheevj/cheevj_benchmark 0 2048 N U 2 7
```

## Small-scale Host convergence regression

`cheevj_small_scale_host_test` calls the public API with a null handle and does not initialize an ACL device. It covers
small and scaled `3x3` Hermitian tridiagonal spectra in eigenvalue-only and vector modes, plus zero-matrix controls.
Build and run it with:

```bash
cmake --build build --target cheevj_small_scale_host_test -j2
LD_LIBRARY_PATH=build${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH} ./build/tests/cheevj/cheevj_small_scale_host_test
```
