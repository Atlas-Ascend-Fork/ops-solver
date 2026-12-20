## CgetriBatched算子实现

## 概述

Solver CgetriBatched算子实现。

## 支持的产品

- Ascend 950PR / Ascend 950DT

本测试通过 `tests/utils/complex_solver_test.h` 驱动 `aclsolverStatus_t` 新接口，仅在 ascend950 构建注册；接口契约见 [CgetriBatched](../../docs/zh/cgetri_batched.md)。

## 目录结构介绍

```
├── cgetri_batched
│   ├── CMakeLists.txt      // 编译工程文件
│   ├── README.md           // 说明文档
│   ├── cgetri_batched_test.cpp       // 算子调用样例
│   ├── ut                  // Host 回归守卫（test_host_*.py）
│   └── st                  // 声明式冒烟套件（tests/common/solver_smoke）
│       ├── cases.json      // 用例与精度判据声明
│       └── golden.py       // CPU 侧数据构造（复现存量 gen_data）
```

## 算子描述

- 算子功能：
    CgetriBatched算子计算批量复数矩阵的逆矩阵，对应的数学表达式为：
    $$A^{-1}A = I$$
    其中$A$为$n \times n$阶非奇异复数方阵，$I$为$n$阶单位矩阵。


- 算子规格：
    <table>
    <tr>
        <td rowspan="1" align="center">算子类型(OpType)</td>
        <td colspan="5" align="center">CgetriBatched</td>
    </tr>
    <tr>
        <td rowspan="6" align="center">算子输入</td>
        <td align="center">name</td>
        <td align="center">shape</td>
        <td align="center">data type</td>
        <td align="left">Description</td>
        <td align="center">format</td>
    </tr>
    <tr>
        <td align="center">n</td>
        <td align="center">[1]</td>
        <td align="center">INT32</td>
        <td align="left">Host 标量，矩阵阶数，取值范围为 [0, 4096]</td>
        <td align="center">Host scalar</td>
    </tr>
    <tr>
        <td align="center">Aarray</td>
        <td align="center">[batchSize]</td>
        <td align="center">COMPLEX64*</td>
        <td align="left">Device 指针数组；每个元素指向一个列主序 LU 矩阵，矩阵列跨度为 lda</td>
        <td align="center">Device pointer array</td>
    </tr>
    <tr>
        <td align="center">lda</td>
        <td align="center">[1]</td>
        <td align="center">INT32</td>
        <td align="left">Host 标量，输入矩阵列跨度，满足 lda &gt;= max(1, n)，允许合法 padding</td>
        <td align="center">Host scalar</td>
    </tr>
    <tr>
        <td align="center">PivotArray</td>
        <td align="center">[batchSize * n]</td>
        <td align="center">INT32</td>
        <td align="left">连续 Device 主元数组；第 b 个矩阵从 PivotArray[b * n] 开始，主元为 1-based；nullptr 表示所有矩阵均为无主元 LU</td>
        <td align="center">Device</td>
    </tr>
    <tr>
        <td align="center">batchSize</td>
        <td align="center">[1]</td>
        <td align="center">INT32</td>
        <td align="left">Host 标量，矩阵数量，取值范围为 [0, 1000000]</td>
        <td align="center">Host scalar</td>
    </tr>
    <tr>
        <td rowspan="3" align="center">算子输出</td>
        <td align="center">Carray</td>
        <td align="center">[batchSize]</td>
        <td align="center">COMPLEX64*</td>
        <td align="left">Device 指针数组；每个元素指向独立的列主序输出矩阵，矩阵列跨度为 ldc</td>
        <td align="center">Device pointer array</td>
    </tr>
    <tr>
        <td align="center">ldc</td>
        <td align="center">[1]</td>
        <td align="center">INT32</td>
        <td align="left">Host 标量，输出矩阵列跨度，满足 ldc &gt;= max(1, n)，允许合法 padding</td>
        <td align="center">Host scalar</td>
    </tr>
    <tr>
        <td align="center">infoArray</td>
        <td align="center">[batchSize]</td>
        <td align="center">INT32</td>
        <td align="left">Device 状态数组：0 表示成功，正值表示首个精确零主元位置，负值表示参数非法</td>
        <td align="center">Device</td>
    </tr>
    <tr>
        <td rowspan="1" align="center">核函数名</td>
        <td colspan="5" align="center">cgetri_batched_kernel</td>
    </tr>
    </table>

- 算子约束：
  - 入参 n 的有效范围为 [0, 4096]，batchSize 的有效范围为 [0, 1000000]（docs/zh/cgetri_batched.md 与 src/cgetri_batched/cgetri_batched_host.cpp InvalidShape 现行口径）。
  - 当 n=0 且 batchSize>0 时，Aarray、PivotArray、Carray 可传 nullptr；算子仍要求有效 Device infoArray（至少 batchSize 个 INT32）并将全部槽位置0，lda、ldc仍须至少为1。
  - lda >= max(1, n)、ldc >= max(1, n)，均支持合法 padding（不要求连续布局）。
  - Aarray/PivotArray/Carray/infoArray 均为 Device 内存：外层指针数组与各矩阵都在 Device。
  - infoArray 逐 batch 写入状态（非"未启用"）：0 表示成功，负值表示参数非法，正值表示该矩阵首个精确零主元位置。
  - PivotArray 传 nullptr 表示所有矩阵均为无主元 LU。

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
  bash build.sh --soc=ascend950 --ops=cgetri_batched --run # --ops=<算子名> --run可选参数，执行测试样例
  ```
  > **运行方式**：冒烟用例已迁入声明式框架（`st/cases.json` + `st/golden.py`），`build.sh --run` 会经由 `tests/common/solver_smoke/runner.py` 生成数据（`tests/cgetri_batched/assets/data/`）、执行并判定。手动运行：
  >
  > ```bash
  > python3 tests/common/solver_smoke/runner.py --op cgetri_batched --build build --soc ascend950
  > ```
  >
  > 测试二进制以 `./tests/cgetri_batched/assets/data/...` 仓库根相对路径读写数据文件，直接运行须在**仓库根目录**下执行。

> **精度判定口径**：`st/cases.json` 声明后向判据 `strategy: inverse_residual`——逐批次把设备逆输出与原始输入相乘（加宽累加后回落 complex64，保留溢出判负），与单位阵逐元素 `np.isclose(rtol=atol=5e-3)` 比较，**每个批次矩阵**的超差占比 ≤ `mismatch_rate = 1e-4`（0.01%，即万分之一）判通过（预算按单个矩阵独立判定，避免大批次平均把单个错误矩阵稀释成假通过，#1245），超预算时整体判失败并指出失败批次索引；任一批次的逆输出整块全零、非有限输入/输出/乘积均直接判失败，不计入超差预算。判定实现见 `tests/common/solver_smoke/compare.py`。

> **确定性**：`st/golden.py` 固定 `np.random.RandomState(42)`，逐字节复现存量 `gen_data.py` 的批量对角占优构造（seed 42 的 randn(batch, n, n) 与 b/i 双层 rand() 消耗次序一致）；修改生成逻辑时须保持 seed 不变或同步更新验证基线。

执行结果如下，说明精度对比成功（每个声明用例一行 JSONL，`"passed": true`）。
  ```bash
  {"op": "cgetri_batched", "case": "cgetri_batched_48_2", "passed": true, ...}
  ```
