## Sgeqrf算子实现

## 概述

Solver Sgeqrf 算子实现（`aclsolverSgeqrf / aclsolverSgeqrf_bufferSize`）。对单精度实数矩阵做 QR 分解（Householder 形式）。

## 支持的产品

- Ascend 950PR / Ascend 950DT

## 目录结构介绍

```
├── sgeqrf
│   ├── CMakeLists.txt       // 编译工程文件
│   ├── README.md            // 说明文档（本文件）
│   ├── sgeqrf_test.cpp      // 算子调用样例与自测
│   ├── st                   // 声明式冒烟：cases.json + golden.py
│   ├── ut                   // Host 判据回归
│   └── assets
│       ├── cases            // sweep/perf 形状清单（174 条、50 条及 padding 子集 30 条）
│       └── data             // runner 生成的声明式输入/输出，不入库
```

## 算子描述

- 算子功能：
    $$A = Q \cdot R$$
    其中 $A$ 为 $m \times n$ 实数矩阵，$Q$ 为 $m \times m$ 正交矩阵，$R$ 为 $m \times n$ 上梯形矩阵（$m=n$ 时为上三角矩阵）。
    返回时 $A$ 中行索引不大于列索引的元素存 $R$、对角以下存 Householder 向量，`TAU` 存各反射子的系数；当 $m<n$ 时，第 $m$ 列之后的列全部属于 $R$。

- 算子规格：

    | 输入/输出 | name | shape | data type | 说明 |
    |---|---|---|---|---|
    | 输入 | m | [1] | int | A 的行数，m >= 0 |
    | 输入 | n | [1] | int | A 的列数，n >= 0 |
    | 输入/输出 | A | [lda, n] | FLOAT32 | 列主序 ND；返回时行索引不大于列索引的区域为 R、对角以下为 V |
    | 输入 | lda | [1] | int | A 的 leading dimension，lda >= max(1, m) |
    | 输出 | TAU | [min(m,n)] | FLOAT32 | 各 Householder 反射子的系数 |
    | 输入 | Workspace / Lwork | [Lwork] | FLOAT32 | device workspace，单位是**元素个数**，由 _bufferSize 查询 |
    | 输出 | devInfo | [1] | INT32 | 0 成功；-i 表示第 i 个参数非法（不计 handle） |

    核函数名：`sgeqrf_mix_kernel`

- 算子约束：主入口的 m 上限为 8192（kernel 的 UB 预算，超出返回 `ACLSOLVER_STATUS_NOT_SUPPORTED`）；n 只需满足 n >= 0，不另设 8192 的固定上限，实际可用值受 workspace 查询返回值和设备内存限制；`lda` 可大于 m（不要求紧凑排布）。

- 调用实现：Host 侧做参数校验与 workspace 布局，使用内核调用符 `<<<>>>` 下发核函数。

## 精度判据

精度判据取任务书 §3.2.1-1（LAPACK **SQRT01**），声明式策略为 `qr_residual`：`ratio = ‖R − Qᵀ·A‖₁ / (m·‖A‖₁·ε)`，阈值 `max(5·ratio_cpu, 0.1)`，不设置 cap。`ratio_cpu` 为同 case 同式的 CPU fp32 参考链路实测值。

| 配置键 | 默认值 |
|---|---|
| `eps` | `2^-24` |
| `dqrt01_factor` | `5` |
| `dqrt01_floor` | `0.1` |
| `dqrt01_cap` | `null`（无上限） |

实数分支只保留 SQRT01 单门，不追加复数 QR 的重构与正交性门；紧凑因子或 tau 含非有限值直接失败。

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
bash build.sh --ops=sgeqrf --soc=Ascend950PR_9579 --run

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

冒烟文件用例由 `st/cases.json` 和 `st/golden.py` 声明，默认覆盖方阵、瘦高、宽扁与零列形状，另有两个 `smoke=false` 全量档。`build.sh --run` 与 CI 均先经公共 runner 生成 `tests/sgeqrf/assets/data/`、执行 `--files` 并以 `qr_residual` 判定，随后仍无参数执行一次 basic，覆盖空问题、非法参数和极小形状等内部边界。

在仓库根目录手动运行声明式套件：

```bash
python3 tests/common/solver_smoke/runner.py --op sgeqrf --build build --soc ascend950
```

文件模式命令与文件契约：

```bash
./build/tests/sgeqrf/sgeqrf_test --files m n [device_id]
```

| 文件 | 形状与布局 | 说明 |
|---|---|---|
| `assets/data/input/A_gm.bin` | `m×n`，float32 行主序 | 原始矩阵 A，测试程序转为紧凑列主序 |
| `assets/data/output/R_gm.bin` | `m×n`，float32 行主序 | 紧凑 QR 因子，上梯形 R 与 Householder 向量 |
| `assets/data/output/tau.bin` | `min(m,n)`，float32 | 反射子系数 |

文件模式只表达正形状，`m=0`、`n=0` 及空 tau 仍由 basic 自检覆盖。`st/golden.py` 按用例种子生成确定性输入，不产出 golden 参考文件。

### 5. 完整自测

从仓库根目录执行以下命令。

```bash
export LD_LIBRARY_PATH="$PWD/build${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cd build/tests/sgeqrf
./sgeqrf_test                                       # 功能 + 参数校验 + 24 个形状（含 m<n）
./sgeqrf_test sweep     ../../../tests/sgeqrf/assets/cases/sgeqrf_cases.txt 48 0   # 全量精度 174 条
./sgeqrf_test perfsweep ../../../tests/sgeqrf/assets/cases/sgeqrf_cases.txt 0      # 全量性能 174 条
./sgeqrf_test sweep     ../../../tests/sgeqrf/assets/cases/sgeqrf_cases_pow2.txt 48 0     # 2^k 与 2^k-1 形状 50 条
./sgeqrf_test sweep     ../../../tests/sgeqrf/assets/cases/sgeqrf_cases_subset.txt 48 8   # padding +8
./sgeqrf_test sweep     ../../../tests/sgeqrf/assets/cases/sgeqrf_cases_subset.txt 48 32  # padding +32
./sgeqrf_test perf 1024 1024 1024 25            # 单形状计时
# perf 参数依次为 m（行数）、n（列数）、lda（主维度）、iters（迭代次数）
```
