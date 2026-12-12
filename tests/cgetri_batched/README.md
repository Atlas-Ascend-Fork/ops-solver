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
│   └── data                // 测试数据目录
│       ├── gen_data.py     // 生成测试数据脚本
│       └── verify_result.py // 验证结果脚本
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
  > **确定性**：`gen_data.py` 固定 `np.random.seed(42)`——产物逐字节可复现。

执行结果如下，说明精度对比成功。
  ```bash


[Success] Case accuracy verification passed.
  ```

> **运行前提**：直接运行测试二进制须在**仓库根目录**下执行（二进制以 `./tests/<op>/data/...` 相对路径读取数据）。

> **精度判定口径**：`verify_result.py` 以 `error_tol = 1e-4` 为判据（A·A⁻¹ 与单位阵逐元素比较，错误元素占比 ≤ 0.01% 判通过（即 error_tol = 1e-4，万分之一））。任一批次的逆矩阵全为零时直接判失败。

直接运行前需重新生成数据（参数与测试一致）：
```bash
python3 tests/cgetri_batched/data/gen_data.py 48 2   # 参数：n、batchSize
./build/tests/cgetri_batched/cgetri_batched_test 0 48 2
python3 tests/cgetri_batched/data/verify_result.py 48 2
```
