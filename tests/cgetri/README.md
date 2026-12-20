## Cgetri算子实现

## 概述

Solver Cgetri算子实现。

## 支持的产品

- Ascend 950PR / Ascend 950DT

本测试通过 `tests/utils/complex_solver_test.h` 驱动 `aclsolverStatus_t` 新接口，仅在 ascend950 构建注册；接口契约见 [Cgetri](../../docs/zh/cgetri.md)。

## 目录结构介绍

```
├── cgetri
│   ├── CMakeLists.txt      // 编译工程文件
│   ├── README.md           // 说明文档
│   ├── cgetri_test.cpp     // 算子调用样例
│   ├── ut                  // Host 回归守卫（test_host_*.py）
│   └── st                  // 声明式冒烟套件（tests/common/solver_smoke）
│       ├── cases.json      // 用例与精度判据声明
│       └── golden.py       // CPU 侧数据构造（复现存量 gen_data）
```

## 算子描述

- 算子功能：
    Cgetri算子计算复数矩阵的逆矩阵，对应的数学表达式为：
    $$A^{-1}A = I$$
    其中$A$为$n \times n$阶非奇异复数方阵，$I$为$n$阶单位矩阵。

- 算子规格：
    <table>
    <tr>
        <td rowspan="1" align="center">算子类型(OpType)</td>
        <td colspan="5" align="center">Cgetri</td>
    </tr>
    <tr>
        <td rowspan="5" align="center">算子输入</td>
        <td align="center">name</td>
        <td align="center">shape</td>
        <td align="center">data type</td>
        <td align="left">Description</td>
        <td align="center">format</td>
    </tr>
    <tr>
        <td align="center">n</td>
        <td align="center">[1]</td>
        <td align="center">INT64</td>
        <td align="left">矩阵A的行数和列数</td>
        <td align="center">\</td>
    </tr>
    <tr>
        <td align="center">A</td>
        <td align="center">[n, n]</td>
        <td align="center">COMPLEX64</td>
        <td align="left">输入为待求逆矩阵经 aclsolverCgetrf 分解后的 packed LU 因子（列主序）；本算子消费该因子与 devIpiv 完成求逆，返回时 A 原地覆写为逆矩阵（与 docs/zh/cgetri.md 一致：输入原始矩阵时应先调用 aclsolverCgetrf）</td>
        <td align="center">ND</td>
    </tr>
    <tr>
        <td align="center">devIpiv</td>
        <td align="center">[n]</td>
        <td align="center">INT32</td>
        <td align="left">aclsolverCgetrf 输出的 1-based 行交换索引，Device 内存；nullptr 仅用于无主元 LU；非法取值（不在对应行范围内）时 devInfo 置 -4 并返回 ACLSOLVER_STATUS_INVALID_VALUE</td>
        <td align="center">ND</td>
    </tr>
    <tr>
        <td align="center">lda</td>
        <td align="center">[1]</td>
        <td align="center">INT64</td>
        <td align="left">A同一列中相邻两行元素间的内存地址偏移量（leading dimension），须满足 lda >= max(1, n)</td>
        <td align="center">\</td>
    </tr>
    <tr>
        <td align="center">info</td>
        <td align="center">[1]</td>
        <td align="center">INT32</td>
        <td align="left">求逆结果信息</td>
        <td align="center">\</td>
    </tr>
    <tr>
        <td rowspan="2" align="center">算子输出</td>
        <td align="center">A</td>
        <td align="center">[n, n]</td>
        <td align="center">COMPLEX64</td>
        <td align="left">输出的逆矩阵</td>
        <td align="center">ND</td>
    </tr>
    <tr>
        <td align="center">info</td>
        <td align="center">[1]</td>
        <td align="center">INT32</td>
        <td align="left">求逆结果信息</td>
        <td align="center">\</td>
    </tr>
    <tr>
        <td rowspan="1" align="center">核函数名</td>
        <td colspan="5" align="center">cgetri_kernel</td>
    </tr>
    </table>


- 算子约束：
  - n 的有效范围为 [0, 4096]（docs/zh/cgetri.md 与 src/cgetri/cgetri_host.cpp InvalidShape 现行口径）。
  - lda >= max(1, n)，支持合法 padding（不要求连续布局）。
  - A、Workspace、devIpiv、devInfo 均为 Device 内存；输入须为 aclsolverCgetrf 输出的 LU 因子，devIpiv 为其 1-based 主元（nullptr 表示无主元 LU）。

- 调用实现
    使用内核调用符<<<>>>调用核函数。

## 编译运行

在本样例根目录下执行如下步骤，编译并执行算子。
- 配置环境变量
  请根据当前环境上CANN开发套件包的安装方式，选择对应配置环境变量的命令。
  - 默认路径，root用户安装CANN软件包
    ```bash
    source /usr/local/Ascend/cann/set_env.sh
    ```

  - 默认路径，非root用户安装CANN软件包
    ```bash
    source $HOME/Ascend/cann/set_env.sh
    ```

  - 指定路径install_path，安装CANN软件包
    ```bash
    source ${install_path}/cann/set_env.sh
    ```

- 样例执行
  ```bash
  bash build.sh --soc=ascend950 --ops=cgetri --run # --ops=<算子名> --run可选参数，执行测试样例
  ```
  > **运行方式**：冒烟用例已迁入声明式框架（`st/cases.json` + `st/golden.py`），`build.sh --run` 会经由 `tests/common/solver_smoke/runner.py` 生成数据（`tests/cgetri/assets/data/`）、执行并判定。手动运行：
  >
  > ```bash
  > python3 tests/common/solver_smoke/runner.py --op cgetri --build build --soc ascend950
  > ```
  >
  > 测试二进制以 `./tests/cgetri/assets/data/...` 仓库根相对路径读写数据文件，直接运行须在**仓库根目录**下执行。

> **精度判定口径**：`st/cases.json` 声明后向判据 `strategy: inverse_residual`——设备逆输出与原始输入相乘（加宽累加后回落 complex64，保留溢出判负）与单位阵逐元素 `np.isclose(rtol=atol=5e-3)` 比较，超差占比 ≤ `mismatch_rate = 1e-4`（0.01%）判通过；非有限输入/输出/乘积直接拒绝。判定实现见 `tests/common/solver_smoke/compare.py`，与存量 `verify_utils.verify_inverse`（RELATIVE_TOL=ABSOLUTE_TOL=5e-3、ERROR_TOL=1e-4）口径一致，迁移不改变严格度。

> **确定性**：`st/golden.py` 固定 `np.random.RandomState(42)`，逐字节复现存量 `gen_data.py` 的对角占优复数矩阵构造（seed 42 的 randn、shuffle 与 n 次 rand 消耗次序一致）；修改生成逻辑时须保持 seed 不变或同步更新验证基线。

执行结果如下，说明精度对比成功（每个声明用例一行 JSONL，`"passed": true`）。
  ```bash
  {"op": "cgetri", "case": "cgetri_32", "passed": true, ...}
  ```
