## Sorgqr算子实现

## 概述

Solver Sorgqr 算子实现（`aclsolverSorgqr / aclsolverSorgqr_bufferSize`）。由 Sgeqrf 输出的 Householder 表示生成显式正交矩阵 Q 的前 n 列。

## 支持的产品

- Ascend 950PR / Ascend 950DT

## 目录结构介绍

```
├── sorgqr
│   ├── CMakeLists.txt       // 编译工程文件
│   ├── README.md            // 说明文档（本文件）
│   ├── sorgqr_test.cpp      // 算子调用样例与自测
│   ├── st                   // 声明式冒烟：cases.json + golden.py
│   ├── ut                   // Host 回归守卫（test_host_*.py）
│   └── assets
│       ├── cases            // sweep/perf 形状清单（165 条及 44 条）
│       └── data             // runner 生成的声明式输入/输出，不入库
```

## 算子描述

- 算子功能：
    $$Q = H_1 H_2 \cdots H_k, \quad H_i = I - \tau_i v_i v_i^{T}$$
    输出 $Q$ 的前 $n$ 列，原地覆盖 $A$。

- 算子规格：

    | 输入/输出 | name | shape | data type | 说明 |
    |---|---|---|---|---|
    | 输入 | m | [1] | int | Q 的行数，m >= 0 |
    | 输入 | n | [1] | int | Q 的列数，0 <= n <= m |
    | 输入 | k | [1] | int | 反射子个数，0 <= k <= n |
    | 输入/输出 | A | [lda, n] | FLOAT32 | 列主序 ND；输入为 Sgeqrf 的输出，返回时被 Q 覆盖 |
    | 输入 | lda | [1] | int | lda >= max(1, m) |
    | 输入 | tau | [k] | FLOAT32 | Sgeqrf 输出的反射子系数 |
    | 输入 | work / lwork | [lwork] | FLOAT32 | device workspace，单位是元素个数 |
    | 输出 | devInfo | [1] | INT32 | 0 成功；-i 第 i 个参数非法 |

    核函数名：`sorgqr_mix_kernel`

- 算子约束：m 上限 4096；**k = 0 不是空问题** —— 此时 Q 为单位阵的前 n 列，仍须真实写出（对齐 LAPACK dorgqr）。

- 调用实现：Host 侧做参数校验与 workspace 布局，使用内核调用符 `<<<>>>` 下发核函数。

## 精度判据

精度判据取任务书 §3.2.1-2（LAPACK **SQRT02**），声明式策略为 `q_unitary_residual`：`ratio = ‖I − QᵀQ‖₁ / (m·ε)`，阈值 `max(5·ratio_cpu, 1.5)`。分母固定取**行数 m**，不随 n 变化。

| 配置键 | 默认值 |
|---|---|
| `eps` | `2^-24` |
| `unitary_factor` | `5` |
| `unitary_floor` | `1.5` |

`k<n` 合法，只消费前 k 个反射子，其余列由 org2r 补单位阵列；Q 非有限或 tau 长度超过 `min(m,n)` 直接失败。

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
bash build.sh --ops=sorgqr --soc=Ascend950PR_9579 --run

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

冒烟文件用例由 `st/cases.json` 和 `st/golden.py` 声明，覆盖方阵、瘦高、完整反射子和两种 `k<n` 形状，另有两个 `smoke=false` 全量档。`build.sh --run` 与 CI 均先经公共 runner 生成 `tests/sorgqr/assets/data/`、执行 `--files` 并以 `q_unitary_residual` 判定，随后仍无参数执行一次 basic，覆盖空问题、`k=0`、非法参数和极小形状。

在仓库根目录手动运行声明式套件：

```bash
python3 tests/common/solver_smoke/runner.py --op sorgqr --build build --soc ascend950
```

文件模式命令与文件契约：

```bash
./build/tests/sorgqr/sorgqr_test --files m n k [device_id]
```

参数须满足 `1 <= k <= n <= m`。`k=0` 由 basic 自检保留，不属于文件模式。

| 文件 | 形状与布局 | 说明 |
|---|---|---|
| `assets/data/input/A_gm.bin` | `m×n`，float32 行主序 | CPU geqrf 生成的 Householder 紧凑因子 |
| `assets/data/input/tau.bin` | `k`，float32 | 前 k 个反射子系数 |
| `assets/data/output/Q_gm.bin` | `m×n`，float32 行主序 | 设备生成的显式 Q |
| `assets/data/output/tau.bin` | `k`，float32 | 原样 tau，供公共 runner 读取 |

`st/golden.py` 按用例种子先执行 CPU geqrf，保证 `(v,tau)` 合法，不产出 golden 参考文件。

### 5. 完整自测

从仓库根目录执行以下命令。

```bash
export LD_LIBRARY_PATH="$PWD/build${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cd build/tests/sorgqr
./sorgqr_test                                      # 功能 + 参数校验 + 14 个形状
./sorgqr_test sweep     ../../../tests/sorgqr/assets/cases/sorgqr_cases.txt 48 0    # 全量精度 165 条
./sorgqr_test perfsweep ../../../tests/sorgqr/assets/cases/sorgqr_cases.txt 0       # 全量性能 165 条
./sorgqr_test sweep     ../../../tests/sorgqr/assets/cases/sorgqr_cases_pow2.txt 48 0   # 2^k 与 2^k-1 形状 44 条
./sorgqr_test sweep     ../../../tests/sorgqr/assets/cases/sorgqr_cases_pow2.txt 48 8   # 同上，padding +8
./sorgqr_test sweep     ../../../tests/sorgqr/assets/cases/sorgqr_cases_pow2.txt 48 32  # 同上，padding +32
```
