# Cgeqrf acceptance adapter

`cgeqrf_adapter.cpp` exports the task's fixed solver adapter v2 protocol and calls
the real `aclsolverCgeqrf` Device column-major API. Transport buffers are compact
Host row-major complex64. Output is packed QR, actual device info and tau.

The unchanged protocol header and shared transport implementation are in
`../complex_qr/solver_adapter.h` and `../complex_qr/adapter_impl.h`.
Build with `cmake -S . -B build -DSOC_VERSION=ascend950 -DBUILD_TEST=ON -DTEST_NAMES=cgeqrf`
and `cmake --build build -j8`. The adapter is `build/tests/cgeqrf/libcgeqrf_adapter.so`.
Selecting `TEST_NAMES=complex_qr` builds all four adapters under `tests/complex_qr`.

See [revised official package instructions](../complex_qr/REVISED_PACKAGE.md).

---

以下为七参数 C++ 接口的文件样例测试说明。测试二进制 `cgeqrf_test` 当前仅在 950 上构建（见本目录 `CMakeLists.txt`），其冒烟用例已迁入声明式框架（`st/cases.json` + `st/golden.py`，判据 `qr_residual`）。`build.sh --run` 的实际行为见下文「编译运行」。

## Cgeqrf算子实现

## 概述

Solver Cgeqrf算子实现。

## 支持的产品

- Atlas A3 训练系列产品/Atlas A3 推理系列产品
- Atlas A2 训练系列产品/Atlas A2 推理系列产品

## 目录结构介绍

```text
├── cgeqrf
│   ├── CMakeLists.txt      // 编译工程文件
│   ├── README.md           // 说明文档
│   ├── cgeqrf_test.cpp     // 算子调用样例
│   ├── cgeqrf_adapter.cpp  // cgeqrf 适配宏定义（供 complex_qr/adapter_impl.h 展开）
│   ├── run_tests.sh        // complex_qr 包运行器转交脚本
│   ├── test_cgeqrf.py      // run_package.sh 调用的设备端校验 CLI（避开 pytest 收集）
│   ├── st                  // 声明式冒烟套件（tests/common/solver_smoke）
│   │   ├── cases.json      // 用例与 qr_residual 精度判据声明
│   │   └── golden.py       // 输入数据构造（复现存量 gen_data，固定 seed=42）
│   └── ut                  // Host 回归守卫（test_host_*.py）
```

## 算子描述

- 算子功能：

    Cgeqrf算子对单精度复数矩阵进行QR分解，对应的数学表达式为：

    $$
    A = Q \cdot R
    $$

    其中$A$为$m \times n$阶单精度复数矩阵，$Q$为酉矩阵，$R$为上三角矩阵，满足：

    $$
    Q^H Q = I
    $$

    其中，$Q^H$表示矩阵$Q$的共轭转置。该算子使用Householder反射表示$Q$矩阵，输出的$R$矩阵和$Q$矩阵的Householder向量合并存储在$A$中，Householder反射系数存储在$tau$中。

    复数矩阵的实部和虚部均为单精度浮点数，数据类型为`COMPLEX64`。

- 算子规格：

    <table>
    <tr>
        <td rowspan="1" align="center">算子类型(OpType)</td>
        <td colspan="5" align="center">Cgeqrf</td>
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
        <td align="center">INT64</td>
        <td align="left">矩阵A的行数</td>
        <td align="center">\</td>
    </tr>
    <tr>
        <td align="center">n</td>
        <td align="center">[1]</td>
        <td align="center">INT64</td>
        <td align="left">矩阵A的列数</td>
        <td align="center">\</td>
    </tr>
    <tr>
        <td align="center">A</td>
        <td align="center">[m, n]</td>
        <td align="center">COMPLEX64</td>
        <td align="left">输入矩阵A，列主序</td>
        <td align="center">ND</td>
    </tr>
    <tr>
        <td align="center">lda</td>
        <td align="center">[1]</td>
        <td align="center">INT64</td>
        <td align="left">A的主维度，表示相邻列首元素之间的内存地址偏移量</td>
        <td align="center">\</td>
    </tr>
    <tr>
        <td rowspan="3" align="center">算子输出</td>
        <td align="center">A</td>
        <td align="center">[m, n]</td>
        <td align="center">COMPLEX64</td>
        <td align="left">输出的R矩阵和Q矩阵的Householder向量，合并存储在A中</td>
        <td align="center">ND</td>
    </tr>
    <tr>
        <td align="center">tau</td>
        <td align="center">[min(m,n)]</td>
        <td align="center">COMPLEX64</td>
        <td align="left">Q矩阵的Householder反射系数</td>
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
        <td colspan="5" align="center">cgeqrf_kernel</td>
    </tr>
    </table>

- 算子约束：

  - `info`参数在当前版本实际未启用。
  - 输入矩阵A按列主序存储。
  - A和tau的数据类型仅支持`COMPLEX64`。
  - `COMPLEX64`数据类型的实部和虚部均为`FLOAT32`。

- 调用实现

    使用内核调用符`<<<>>>`调用核函数。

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

  - 指定路径`install_path`，安装CANN软件包

    ```bash
    source ${install_path}/cann/set_env.sh
    ```

- 样例执行

  ```bash
  bash build.sh --soc=ascend910b --ops=cgeqrf --run # 请按实际机型替换 --soc：Atlas A2 用 ascend910b，Atlas A3 用 ascend910_93；--run 可选，用于执行测试样例
  ```

  `--run` 分两段执行。其一，声明式冒烟套件（`st/cases.json` + `st/golden.py`）经 `tests/common/solver_smoke/runner.py` 生成数据、运行 `cgeqrf_test` 并按 `qr_residual` 判据比对，文件样例的 `cgeqrf_test` 由此纳入 `--run` 覆盖（见下文声明式套件）。其二，本目录提供 `run_tests.sh`，`build.sh --run` 经它转入 `tests/complex_qr/run_package.sh`——非 950（如 `ascend910b`、`ascend910_93`）只执行 Host 侧 ABI 桩检查 `cgeqrf_arch_mismatch`，退出码 0 即记为 Passed；950 执行 `test_cgeqrf.py`（见下文 Independent regression）。

- 声明式冒烟套件（手动执行）

  `cgeqrf_test` 仅在 950 上构建（非 950 时 `CMakeLists.txt` 输出 WARNING 并跳过），需在 950 环境先以 950 编译（如 `bash build.sh --soc=ascend950 --ops=cgeqrf`），再在**仓库根目录**下执行：

  ```bash
  python3 tests/common/solver_smoke/runner.py --op cgeqrf --build build --soc ascend950
  ```

  runner 会按 `st/golden.py` 生成输入（`tests/cgeqrf/assets/data/input/A_gm.bin`）、逐用例调用 `cgeqrf_test <device> <m> <n>`，并由 `tests/common/solver_smoke/compare.py` 的 `qr_residual` 策略读取 `assets/data/output/`（`R_gm.bin` + `tau.bin`）完成判定。非 950 时 `st/cases.json` 的 `requires_arch` 门控使 runner 输出 `skipped` 并以 0 退出。

  > **运行前提**：测试二进制以 `./tests/cgeqrf/assets/data/...` 仓库根相对路径读写数据文件（行为样例同其余声明算子），直接运行须在**仓库根目录**下执行。

  > **精度判定口径**：`qr_residual` 与存量 `verify_result.py`（已随迁移删除）同源，严格度不变，含三判据：其一 DQRT01 后向比 `ratio = ‖R − Q^H A‖₁ / (m·‖A‖₁·eps)`，阈值 `min(30, max(10·ratio_cpu, 10))`，其中 `ratio_cpu` 为同一 A 上 f32 LAPACK（`cgeqrf`+`cungqr`）的同一比值，LAPACK 不可得时按 1.0；其二重构 `A_recon = Q·R` 与原矩阵按 `atol + rtol·|A|`（`2^-13`）逐元素比对，超差占比须 ≤ 1%，或以 Frobenius 范数判据兜底，且逐元素误差受 ULP 锚定硬限 `max(1e-2, 32·ULP)` 约束；其三正交性 `max|Q^H Q − I| ≤ 1e-4`。复数 Householder 因子相位不唯一，不做逐元素因子比对。

  > **确定性**：`st/golden.py` 固定 `np.random.RandomState(42)`，逐字节复现存量 `gen_data.py` 的 `np.random.seed(42)` 全局流构造（含零列注入 #854 口径）；修改生成逻辑时须保持 seed 不变或同步更新验证基线。

## Independent regression

`test_cgeqrf.py` exercises only the `cgeqrf` public API with CPU references, padded layouts and numerical checks.
The default `run_tests.sh BUILD_DIR` runs this test, not the complete QR pipeline.
Use `(cd build && ctest -R cgeqrf_independent --output-on-failure)`.
`tests/complex_qr` contains cross-operator integration, shared contract and boundary regressions.
