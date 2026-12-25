## Cgetrf算子实现

## 概述

Solver Cgetrf算子实现。

## 支持的产品

- Ascend 950PR / Ascend 950DT

本测试通过 `tests/utils/complex_solver_test.h` 驱动 `aclsolverStatus_t` 新接口（含 `aclsolverCgetrf_bufferSize` workspace 查询），仅在 ascend950 构建注册；接口契约见 [Cgetrf](../../docs/zh/cgetrf.md)。

## 目录结构介绍

```
├── cgetrf
│   ├── CMakeLists.txt      // 编译工程文件
│   ├── README.md           // 说明文档
│   ├── cgetrf_test.cpp     // 算子调用样例
│   ├── cgetrf_lapack_test.cpp // 与 LAPACK xGETRF 对比的一致性测试（GoogleTest）
│   ├── ut                  // Host 回归守卫（test_host_*.py）
│   └── st                  // 声明式冒烟套件（tests/common/solver_smoke）
│       ├── cases.json      // 用例与精度判据声明
│       └── golden.py       // CPU 侧数据构造（复现存量 gen_data）
```

`cgetrf_lapack_test` 以系统 LAPACK 的 `xGETRF` 为参考，检查设备结果的 `info`、主元下标范围和归一化残差。它依赖系统 LAPACK 和 GoogleTest（可由仓库根目录的 `install_deps.sh` 安装），`build.sh --run` 和 CI 冒烟会自动运行它，退出码 0 即通过。用例定义在 `tests/utils/getrf_lapack_test.h`。

## 算子描述

- 算子功能：
    Cgetrf算子对复数矩阵进行LU分解，对应的数学表达式为：
    $$P \cdot A = L \cdot U$$
    其中$A$为$m \times n$阶复数矩阵，$P$为置换矩阵，$L$为单位下三角矩阵，$U$为上三角矩阵。

- 算子规格：
    <table>
    <tr>
        <td rowspan="1" align="center">算子类型(OpType)</td>
        <td colspan="5" align="center">Cgetrf</td>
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
        <td align="center">m</td>
        <td align="center">[1]</td>
        <td align="center">INT32</td>
        <td align="left">矩阵A的行数</td>
        <td align="center">\</td>
    </tr>
    <tr>
        <td align="center">n</td>
        <td align="center">[1]</td>
        <td align="center">INT32</td>
        <td align="left">矩阵A的列数</td>
        <td align="center">\</td>
    </tr>
    <tr>
        <td align="center">A</td>
        <td align="center">[m, n]</td>
        <td align="center">COMPLEX64</td>
        <td align="left">输入矩阵A，列主序（Device 内存）</td>
        <td align="center">ND</td>
    </tr>
    <tr>
        <td align="center">lda</td>
        <td align="center">[1]</td>
        <td align="center">INT32</td>
        <td align="left">A同一列中相邻两行元素间的偏移量（leading dimension），需满足 lda &gt;= max(1, m)，支持列尾 padding</td>
        <td align="center">\</td>
    </tr>
    <tr>
        <td rowspan="3" align="center">算子输出</td>
        <td align="center">A</td>
        <td align="center">[m, n]</td>
        <td align="center">COMPLEX64</td>
        <td align="left">输出的L和U矩阵，L和U合并存储在A中</td>
        <td align="center">ND</td>
    </tr>
    <tr>
        <td align="center">ipiv</td>
        <td align="center">[min(m,n)]</td>
        <td align="center">INT32</td>
        <td align="left">置换矩阵的pivot信息</td>
        <td align="center">ND</td>
    </tr>
    <tr>
        <td align="center">info</td>
        <td align="center">[1]</td>
        <td align="center">INT32</td>
        <td align="left">分解结果信息</td>
        <td align="center">\</td>
    </tr>
    <tr>
        <td rowspan="1" align="center">核函数名</td>
        <td colspan="5" align="center">cgetrf_kernel</td>
    </tr>
    </table>


- 算子约束：
  - m 的有效范围为 [0, 4096]，n 的有效范围为 [0, 8192]（与 docs/zh/cgetrf.md 及 src/cgetrf/cgetrf_host.cpp InvalidShape 现行口径一致）；空问题 m=0 或 n=0 成功返回并写 devInfo=0。
  - lda >= max(1, m)，支持合法 padding（leading-dimension 间隙保留，不要求连续布局）。
  - A、Workspace、devIpiv、devInfo 均为 Device 内存；devIpiv 可为 nullptr（不选主元），非空时返回 min(m, n) 个 1-based 行交换索引。
  - devInfo 为 0 表示成功，-i 表示除 handle 外第 i 个参数非法，正值表示首个精确零主元位置（1-based）。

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
  bash build.sh --soc=ascend950 --ops=cgetrf --run # --ops=<算子名> --run可选参数，执行测试样例
  ```

  > **运行方式**：冒烟用例已迁入声明式框架（`st/cases.json` + `st/golden.py`），`build.sh --run` 会经由 `tests/common/solver_smoke/runner.py` 生成数据（`tests/cgetrf/assets/data/`）、执行并判定。手动运行：
  >
  > ```bash
  > python3 tests/common/solver_smoke/runner.py --op cgetrf --build build --soc ascend950
  > ```
  >
  > 测试二进制以 `./tests/cgetrf/assets/data/...` 仓库根相对路径读写数据文件，直接运行须在**仓库根目录**下执行。

> **精度判定口径**：`st/cases.json` 声明后向判据——LU 输出走 `strategy: lu_residual`（按设备主元重排 `P·A`，重建 `L·U` 逐元素比较，`rtol = 1e-3`、超差元素占比 `mismatch_rate ≤ 1e-4`；非有限输入/因子/乘积与非整数 dtype 主元数组直接拒绝，参考为 0 的位置退化为绝对误差），主元输出走 `strategy: pivot`（每个 1-based 主元须为整数 dtype 且落在 `[i+1, m]`）。判定实现见 `tests/common/solver_smoke/compare.py`，与存量 `verify_result.py`（eps = 1e-3、error_tol = 1e-4）口径一致，迁移不改变严格度。

> **确定性**：`st/golden.py` 固定 `np.random.RandomState(149)`，逐字节复现存量 `gen_data.py` 的整数矩阵构造（CI 稳定性与排障比对前提）；修改生成逻辑时须保持 seed 不变或同步更新验证基线。

执行结果如下，说明精度对比成功（每个声明用例一行 JSONL，`"passed": true`）。
  ```bash
  {"op": "cgetrf", "case": "cgetrf_32_32", "passed": true, ...}
  ```
