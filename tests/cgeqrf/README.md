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

以下为七参数 C++ 接口的文件样例测试说明。测试二进制 `cgeqrf_test` 当前仅在 950 上构建（见本目录 `CMakeLists.txt`），`build.sh --run` 的实际行为见下文「编译运行」。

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
│   └── data                // 测试数据目录
│       ├── gen_data.py     // 生成测试数据脚本
│       └── verify_result.py // 验证结果脚本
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

  `--run` 不运行文件样例的 `cgeqrf_test`（`gen_data.py` 与 `verify_result.py` 同样不运行）：本目录提供 `run_tests.sh`，`build.sh --run` 经它转入 `tests/complex_qr/run_package.sh`——非 950（如 `ascend910b`、`ascend910_93`）只执行 Host 侧 ABI 桩检查 `cgeqrf_arch_mismatch`，退出码 0 即记为 Passed；950 执行 `test_cgeqrf.py`（见下文 Independent regression）。

- 文件样例手动执行

  `cgeqrf_test` 仅在 950 上构建（非 950 时 `CMakeLists.txt` 输出 WARNING 并跳过），需在 950 环境先以 950 编译（如 `bash build.sh --soc=ascend950 --ops=cgeqrf`），再在**仓库根目录**下依次执行：

  ```bash
  python3 tests/cgeqrf/data/gen_data.py 1024 256
  LD_LIBRARY_PATH="build${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" build/tests/cgeqrf/cgeqrf_test 0 1024 256
  python3 tests/cgeqrf/data/verify_result.py 1024 256
  ```

  > **运行前提**：测试二进制以 `./tests/<op>/data/...` 相对路径读写数据文件，须在**仓库根目录**下执行（`gen_data.py` 与 `verify_result.py` 已改为按脚本所在目录解析路径，从任意 cwd 均可产出/读取；只有测试二进制仍依赖仓库根目录）。

## Independent regression

`test_cgeqrf.py` exercises only the `cgeqrf` public API with CPU references, padded layouts and numerical checks.
The default `run_tests.sh BUILD_DIR` runs this test, not the complete QR pipeline.
Use `(cd build && ctest -R cgeqrf_independent --output-on-failure)`.
`tests/complex_qr` contains cross-operator integration, shared contract and boundary regressions.
