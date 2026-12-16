## Sormqr算子实现

## 概述

Solver Sormqr 算子实现（`aclsolverSormqr / aclsolverSormqr_bufferSize`）。把 Sgeqrf 得到的 op(Q) 左乘或右乘到矩阵 C 上（不显式构造 Q）。

## 支持的产品

- Ascend 950PR / Ascend 950DT

## 目录结构介绍

```
├── sormqr
│   ├── CMakeLists.txt       // 编译工程文件
│   ├── README.md            // 说明文档（本文件）
│   ├── sormqr_test.cpp      // 算子调用样例与自测
│   ├── st                   // 声明式冒烟：cases.json + golden.py
│   ├── ut                   // Host 判据回归
│   └── assets
│       ├── cases            // sweep/perf 形状清单（189 条及 46 条）
│       └── data             // runner 生成的声明式输入/输出，不入库
```

## 算子描述

- 算子功能：
    $$C \leftarrow \mathrm{op}(Q) \cdot C \;(\text{side} = \mathrm{LEFT}), \qquad C \leftarrow C \cdot \mathrm{op}(Q) \;(\text{side} = \mathrm{RIGHT})$$
    `trans = N` 时 $\mathrm{op}(Q) = Q$；`trans = T` 或 `C` 时 $\mathrm{op}(Q) = Q^{T}$（实数下两者等价）。

- 算子规格：

    | 输入/输出 | name | shape | data type | 说明 |
    |---|---|---|---|---|
    | 输入 | side | [1] | aclsolverSideMode_t | LEFT / RIGHT |
    | 输入 | trans | [1] | aclsolverOperation_t | N / T / C |
    | 输入 | m, n | [1] | int | C 的行数与列数，均 >= 0 |
    | 输入 | k | [1] | int | 反射子个数，0 <= k <= nq（nq = side==LEFT ? m : n） |
    | 输入 | A | [lda, k] | FLOAT32 | 列主序 ND，Sgeqrf 的输出；lda >= max(1, nq) |
    | 输入 | tau | [k] | FLOAT32 | 反射子系数 |
    | 输入/输出 | C | [ldc, n] | FLOAT32 | 列主序 ND，原地更新；ldc >= max(1, m) |
    | 输入 | work / lwork | [lwork] | FLOAT32 | device workspace，单位是元素个数 |
    | 输出 | devInfo | [1] | INT32 | 0 成功；-i 第 i 个参数非法 |

    核函数名：`sormqr_mix_kernel`

- 算子约束：nq 上限 4096；`k = 0` 时 op(Q) = I，C 原样返回。

- 调用实现：Host 侧做参数校验与 workspace 布局，使用内核调用符 `<<<>>>` 下发核函数。

## 精度判据

精度判据取任务书 §3.2.1-3（LAPACK **SQRT03**），声明式策略为 `ormqr_backward_residual`：`ratio = ‖op2 − op1‖₁ / (nq·‖C‖₁·ε)`，阈值 `max(5·ratio_cpu, 0.1)`。其中 op1 是本接口的输出，op2 是**设备参考路径** —— 同一份 `(v,tau)` 先经 `aclsolverSorgqr` 生成显式 `nq×nq` 的 Q 再按存储 dtype 做矩阵乘；CPU org2r 仅用于计算 `ratio_cpu`，不得替代设备 Q。

| 配置键 | 默认值 |
|---|---|
| `eps` | `2^-24` |
| `multiply_factor` | `5` |
| `multiply_floor` | `0.1` |

op1、tau、Householder 因子或设备 Q 含非有限值直接失败。`side=L/R`、`trans=N/T/C` 均按 SQRT03 原口径处理。

## 编译运行

### 1. 前置依赖

| 依赖 | 说明 |
|---|---|
| 硬件 | Ascend 950PR（`npu-smi info` 的 Name 应为 `Ascend950PR`） |
| CANN | 9.0.0 及以上。本算子的自测在 **CANN 9.1.0**（`V100R001C11SPC001B243`）、驱动 **25.7.rc1.6** 上完成 |
| CATLASS | QR 系列的 GEMM 层基于 CATLASS（cann/catlass，固定提交 `e420328d…`），由 `cmake/third_party/catlass-fetch.cmake` 在 Ascend 950 系列 SOC 构建时（`SOC_VERSION` 小写后以 `ascend950` 开头，如本文命令使用的 `--soc=Ascend950PR_9579`）自动下载并校验 SHA256，**无需手动 clone**；离线环境可预先把归档放到 `third_party/cache/catlass-e420328d38945dea53ac8ee56795215db20b943b.tar.gz`。任务书 §2.2 明文允许"基于 AscendC/CATLASS 实现" |

### 2. 配置环境变量

```bash
source /usr/local/Ascend/cann/set_env.sh
```

### 3. 编译

两种方式都可以，推荐第一种（仓自带脚本）：

```bash
# 方式一：仓自带 build.sh
bash build.sh --ops=sormqr --soc=Ascend950PR_9579 --run

# 方式二：直接调 cmake（五个算子一起编）
export LINUX_INCLUDE_PATH=$ASCEND_HOME_PATH/$(uname -m)-linux/include
export EAGER_LIBRARY_PATH=$ASCEND_HOME_PATH/lib64
cmake -S . -B build -DSOC_VERSION=Ascend950PR_9579 \
         -DCMAKE_BUILD_TYPE=Release -DBUILD_TEST=ON \
         "-DTEST_NAMES=sgeqrf;sorgqr;sormqr;xlarft;sgels"
cmake --build build -j16
```

> 950 构建始终校验并解包固定提交的 CATLASS 归档。离线构建请按[缓存准备说明](../cholesky/README.md#环境和依赖)放置官方归档；`CATLASS_HOME` 只指定优先搜索的头文件目录。

### 4. 官方文件样例

冒烟文件用例由 `st/cases.json` 和 `st/golden.py` 声明，覆盖 L/N、L/T、R/N、R/T 与 L/C，另有一个 `smoke=false` 全量档。`build.sh --run` 与 CI 均先经公共 runner 生成 `tests/sormqr/assets/data/`、执行 `--files` 并以 `ormqr_backward_residual` 判定，随后仍无参数执行一次 basic，覆盖空问题、`k=0`、非法参数和转置别名边界。

在仓库根目录手动运行声明式套件：

```bash
python3 tests/common/solver_smoke/runner.py --op sormqr --build build --soc ascend950
```

文件模式命令与文件契约：

```bash
./build/tests/sormqr/sormqr_test --files m n k side trans [device_id]
```

`side` 为 `L/R`，`trans` 为 `N/T/C`，且 `1 <= k <= nq`（`side=L` 时 `nq=m`，否则 `nq=n`）。

| 文件 | 形状与布局 | 说明 |
|---|---|---|
| `assets/data/input/A_gm.bin` | `nq×k`，float32 行主序 | Householder 紧凑因子 |
| `assets/data/input/tau.bin` | `k`，float32 | 反射子系数 |
| `assets/data/input/C_gm.bin` | `m×n`，float32 行主序 | 原始矩阵 C |
| `assets/data/output/C_gm.bin` | `m×n`，float32 行主序 | 被测 op1 |
| `assets/data/output/Q_gm.bin` | `nq×nq`，float32 行主序 | 同一二进制内设备 sorgqr 生成的显式 Q，仅供 op2 |
| `assets/data/output/tau.bin` | `k`，float32 | 原样 tau，供公共 runner 读取 |

文件模式只表达正形状，`k=0` 等边界由 basic 自检覆盖。`st/golden.py` 按用例种子生成合法 Householder 因子和 C，不产出 golden 参考文件。

### 5. 完整自测

从仓库根目录执行以下命令。

```bash
export LD_LIBRARY_PATH="$PWD/build${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cd build/tests/sormqr
./sormqr_test                                       # 功能 + 参数校验 + 12 形状 x 6 种 (side,trans)
./sormqr_test sweep     ../../../tests/sormqr/assets/cases/sormqr_cases.txt 32 0     # 全量精度 189 条
./sormqr_test perfsweep ../../../tests/sormqr/assets/cases/sormqr_cases.txt          # 全量性能 189 条
./sormqr_test sweep     ../../../tests/sormqr/assets/cases/sormqr_cases_pow2.txt 32 0    # 2^k 与 2^k-1 形状 46 条
./sormqr_test sweep     ../../../tests/sormqr/assets/cases/sormqr_cases_pow2.txt 32 8    # 同上，padding +8
./sormqr_test sweep     ../../../tests/sormqr/assets/cases/sormqr_cases_pow2.txt 32 32   # 同上，padding +32
./sormqr_test floor                                 # 启动地板分解（空同步 / memsetAsync / 单次调用）
./sormqr_test chain 512 512                         # 连续下发探测（中间不同步 vs 中间同步，逐位比对）
# chain 参数依次为 m（行数）、n（列数）
```
