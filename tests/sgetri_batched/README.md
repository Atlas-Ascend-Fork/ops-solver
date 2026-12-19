## SgetriBatched算子实现

## 概述

Solver SgetriBatched算子实现。

本目录包含公开Device接口的基础测试和官方固定v2协议adapter。基础测试在程序内准备小规模输入，并检查实际Device输出、INFO、padding输入、空问题、非法维数和三次串行调用的bit-wise一致性。

## 支持的产品

- Ascend 950PR

使用仓库README列出的配套CANN环境；其他产品的当前实数Device接口验证状态见接口文档。

## 目录结构介绍

```text
├── sgetri_batched
│   ├── CMakeLists.txt              // 编译工程文件
│   ├── README.md                   // 说明文档
│   ├── sgetri_batched_test.cpp              // 基础功能与边界测试（--files 模式承载声明式文件用例）
│   ├── sgetri_batched_adapter.cpp           // 固定协议与公开Device接口之间的适配
│   ├── solver_adapter.h            // 官方固定v2协议定义
│   ├── st                          // 声明式冒烟套件（tests/common/solver_smoke）
│   │   ├── cases.json              // 用例与精度判据声明（原矩阵输入，逐 batch A@Ainv≈I）
│   │   └── golden.py               // CPU 侧数据构造（共用批量求逆家族生成器）
│   └── ut                          // Host 回归守卫（batch 超限 info 单槽错误码）
```

构建产物为 `sgetri_batched_test` 和 `libsgetribatched_adapter.so`。

## 算子描述

- 算子功能：

    SgetriBatched算子计算实数矩阵的逆矩阵，对应的数学表达式为：
    $$C A_{\mathrm{original}} = I$$
    其中C为输出逆矩阵。输入为已经分解的LU与对应主元。

- 算子规格：

    <table>
    <tr>
        <td rowspan="1" align="center">算子类型(OpType)</td>
        <td colspan="5" align="center">SgetriBatched</td>
    </tr>
    <tr>
        <td rowspan="7" align="center">算子输入</td>
        <td align="center">name</td>
        <td align="center">shape</td>
        <td align="center">data type</td>
        <td align="center">Description</td>
        <td align="center">format</td>
    </tr>
    <tr>
        <td align="center">n</td>
        <td align="center">[1]</td>
        <td align="center">INT32</td>
        <td align="left">每个方阵的行数和列数，Host标量</td>
        <td align="center">\</td>
    </tr>
    <tr>
        <td align="center">Aarray</td>
        <td align="center">[batchSize]</td>
        <td align="center">Device指针</td>
        <td align="left">Device指针数组，n&gt;0且batchSize&gt;0时所指矩阵为Device列主序packed LU；n=0时可为nullptr</td>
        <td align="center">ND</td>
    </tr>
    <tr>
        <td align="center">lda</td>
        <td align="center">[1]</td>
        <td align="center">INT32</td>
        <td align="left">每个输入矩阵的列步长，lda≥max(1,n)，Host标量</td>
        <td align="center">\</td>
    </tr>
    <tr>
        <td align="center">PivotArray</td>
        <td align="center">[batchSize,n]</td>
        <td align="center">INT32</td>
        <td align="left">Device连续主元数组，1-based；nullptr表示不选主元</td>
        <td align="center">ND</td>
    </tr>
    <tr>
        <td align="center">ldc</td>
        <td align="center">[1]</td>
        <td align="center">INT32</td>
        <td align="left">每个输出矩阵的列步长，至少为max(1,n)，Host标量</td>
        <td align="center">\</td>
    </tr>
    <tr>
        <td align="center">batchSize</td>
        <td align="center">[1]</td>
        <td align="center">INT32</td>
        <td align="left">矩阵数量，Host标量</td>
        <td align="center">\</td>
    </tr>
    <tr>
        <td rowspan="3" align="center">算子输出</td>
        <td align="center">name</td>
        <td align="center">shape</td>
        <td align="center">data type</td>
        <td align="center">Description</td>
        <td align="center">format</td>
    </tr>
    <tr>
        <td align="center">Carray</td>
        <td align="center">[batchSize]</td>
        <td align="center">Device指针</td>
        <td align="left">Device指针数组，n&gt;0且batchSize&gt;0时指向独立的Device列主序逆矩阵；n=0时可为nullptr</td>
        <td align="center">ND</td>
    </tr>
    <tr>
        <td align="center">infoArray</td>
        <td align="center">[batchSize]</td>
        <td align="center">INT32</td>
        <td align="left">Device实际状态；0成功、正值奇异、负值参数错误</td>
        <td align="center">ND</td>
    </tr>
    <tr>
        <td rowspan="1" align="center">核函数名</td>
        <td colspan="5" align="center">real_lu_small_kernel、real_lu_inverse_kernel及分块求逆核</td>
    </tr>
    </table>

- 算子约束：

  - 每个输入矩阵须为已分解LU，PivotArray须与分解结果对应；nullptr表示不选主元的LU。
  - 输入、输出矩阵均使用Device列主序，支持合法lda、ldc padding；各输出矩阵彼此不重叠，并与输入矩阵、主元、INFO及两组Device指针数组的有效访问范围不重叠。不同缓冲区可以位于同一Device分配的不同区域；输入矩阵之间允许只读区域重叠。
  - 指针数组本身和所指向的矩阵均在Device；输入矩阵可位于独立分配中。
  - batchSize=0时在标量参数校验后成功返回；n=0且batchSize>0时，Aarray、PivotArray和Carray可为nullptr，只有有效Device infoArray（至少batchSize个INT32）必需并向全部槽位写0；lda、ldc仍须≥1。
  - 工作区由handle内部管理，计算接口没有调用方workspace参数。

- 调用实现

    adapter把紧凑Host行主序传输缓冲转换为Device列主序，通过 `aclsolverSgetriBatched` 调用实际公开接口；同步后读取实际输出和INFO。布局转换、数据搬运和输入恢复在目标性能采集区间外完成。

    完整函数原型、内存容量和返回码见[SgetriBatched接口说明](../../docs/zh/sgetri_batched.md)。

## 编译运行

在仓库根目录下执行如下步骤，编译并执行算子。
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
  bash build.sh --soc=ascend950 --ops=sgetri_batched --run
  ```

  命令构建算子库、本接口adapter和基础测试，并运行 `sgetri_batched_test`。成功时程序打印包含
  `sgetri_batched basic tests PASS` 的摘要，构建脚本打印 `[PASS] sgetri_batched_test (basic functionality and boundaries)`。

- 已构建后直接运行，参数为设备号：

  ```bash
  LD_LIBRARY_PATH="$PWD/build${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ./build/tests/sgetri_batched/sgetri_batched_test 0
  ```

- 独立构建本目录，链接已固定的算子库：

  ```bash
  cmake -S tests/sgetri_batched -B build-sgetri_batched \
    -DOPS_SOLVER_LIBRARY="$PWD/build/libops_solver.so"
  cmake --build build-sgetri_batched -j8
  LD_LIBRARY_PATH="$PWD/build${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ./build-sgetri_batched/sgetri_batched_test 0
  ```

  如需链接其他位置的固定算子库，替换 `OPS_SOLVER_LIBRARY`；CANN头文件及ascendcl由当前环境查找。

### 官方文件样例

批量求逆冒烟用例已迁入声明式框架（`st/cases.json` + `st/golden.py`：48x48 双矩阵、16x16 三矩阵，覆盖分块与非分块路径），`build.sh --run` 与 CI 冒烟都会经由公共 runner 生成数据（`tests/sgetri_batched/assets/data/`）、执行 `--files` 模式并以 `inverse_residual` 判据（逐 batch `A@Ainv≈I`、`np.isclose(rtol=atol=5e-3)`、**每个批次矩阵**的超差占比 ≤ `1e-4`（预算按单个矩阵独立判定，#1245）、整块全零逆输出硬失败）判定；随后仍保留无参数 basic 二次执行，覆盖奇异/极小尺寸/行间隙等边界守卫。手动运行（在仓库根目录）：

```bash
python3 tests/common/solver_smoke/runner.py --op sgetri_batched --build build --soc ascend950
```

文件模式参数为 `--files n batch [device_id]`。输入文件是原矩阵 A（[batch,n,n] 行主序）：测试程序按 batch 转换为Device列主序（lda=n 紧凑打包），先在设备上逐 batch 执行Sgetrf并检查实际INFO，再以设备指针数组调用 `aclsolverSgetriBatched`（ldc=n）。同步后要求逐 batch INFO=0，逆矩阵转换回行主序写入 `tests/sgetri_batched/assets/data/output/Ainv_gm.bin`，由公共 runner 以 `inverse_residual` 判据校验。

`st/golden.py` 与 smatinv_batched 共用 `tests/utils/batched_inverse_fixture.py` 的实数批量求逆生成器（`np.random.RandomState(42)` 对角占优），不产出 golden 参考文件——判据只依赖原始输入与设备逆输出。该文件样例用于接口回归；正式性能自测的前置LU准备在目标采集区间外完成。


> **CMake 版本要求**：本测试目录的 `CMakeLists.txt` 显式声明 `cmake_minimum_required(3.18)`，并在 `find_path`/`find_library` 中使用 `REQUIRED` 参数（CMake 3.18 新增），构建包含本测试的 `bash build.sh --run` 时需要 cmake >= 3.18（见 [快速安装](../../docs/zh/install/quick_install.md) 的依赖清单）。

## 官方测试协议接入

`solver_adapter.h` 保持官方固定v2协议定义。descriptor声明 `sgetribatched`、`float32`、
`device` 和 `column_major`，并给出实际公开函数地址；传输缓冲按紧凑Host行主序存放，
adapter负责Device分配和列主序转换，保留有效leading dimension padding。

调用方拥有handle和stream。`create_v2` 检查容量并准备资源；`reset_v2` 恢复输入、主元和哨兵；
`execute` 调用实际公开算子；调用方同步stream后，`readback_v2` 读取数值输出和实际INFO；
`destroy` 清理资源，并支持空state及部分初始化状态。

adapter返回码为0成功、1协议参数错误、2分配失败、3运行时错误、4workspace查询失败。
`dut_status` 单独返回原始算子状态码，数值结果和INFO由测试调用方判定。

## 完整自测

官方任务包全量用例由随自验证材料提供的独立 `lu950-selftest/run_package.py` 调用本adapter执行。
通过 `--package-root` 指定对应任务包，使用包内原始 `gen_data.py`、`verify_accuracy.py`、
`verify_perf.py`、冻结CPU参考和GPU性能基准；各参数和命令见该独立工程README。

精度和INFO按任务包脚本判定。性能使用 `msprof op` 采集目标接口调用的完整kernel明细，
汇总后按 `T_NPU≤T_GPU/0.35` 判定；输入生成、布局转换、搬运、输入恢复及求逆所需的前置分解
均在目标计算采集区间外完成。采集工具版本和环境兼容处理记录在自验证材料中。

基础测试的重构检查用于快速回归，全量自测的输入、参考与判据来自对应官方任务包。
逐用例精度、INFO、性能结果及原始日志随固定版本的自验证材料交付。
