## Spotrf算子实现

## 概述

Solver Spotrf算子实现。

## 支持的产品

- Atlas A3 训练系列产品/Atlas A3 推理系列产品
- Atlas A2 训练系列产品/Atlas A2 推理系列产品

## 目录结构介绍

```
├── spotrf
│   ├── CMakeLists.txt      // 编译工程文件
│   ├── README.md           // 说明文档
│   ├── spotrf_test.cpp     // 算子调用样例
│   └── data                // 测试数据目录
│       ├── gen_data.py     // 生成测试数据脚本
│       └── verify_result.py // 验证结果脚本
```

## 算子描述

- 算子功能：
    Spotrf算子对实数矩阵进行cholesky分解，对应的数学表达式为：
    $$A = L \cdot L^T$$
    其中$A$为$n \times n$阶实数对称正定矩阵，$L$为对角元为正的下三角矩阵，$L^T$为上三角矩阵。
    当`uplo='L'`时，分解结果$L$存储在A的下三角；当`uplo='U'`时，按$A = U^T \cdot U$分解（$U = L^T$），分解结果$U$存储在A的上三角。

- 算子规格：
    <table>
    <tr>
        <td rowspan="1" align="center">算子类型(OpType)</td>
        <td colspan="5" align="center">Spotrf</td>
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
        <td align="left">矩阵A的列数和行数</td>
        <td align="center">\</td>
    </tr>
    <tr>
        <td align="center">A</td>
        <td align="center">[n, n]</td>
        <td align="center">FLOAT32</td>
        <td align="left">输入矩阵A，行主序</td>
        <td align="center">ND</td>
    </tr>
    <tr>
        <td align="center">lda</td>
        <td align="center">[1]</td>
        <td align="center">INT64</td>
        <td align="left">A左右相邻元素间的内存地址偏移量（当前约束为N）</td>
        <td align="center">\</td>
    </tr>
    <tr>
        <td rowspan="3" align="center">算子输出</td>
        <td align="center">A</td>
        <td align="center">[n, n]</td>
        <td align="center">FLOAT32</td>
        <td align="left">输出分解结果：uplo='L'时为下三角矩阵L，存储在A的下三角；uplo='U'时为上三角矩阵U（即$L^T$），存储在A的上三角</td>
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
        <td colspan="5" align="center">spotrf_kernel</td>
    </tr>
    </table>


- 算子约束：
    - 输入矩阵A必须为对称正定（SPD）方阵，当前仅支持FLOAT32数据类型；m == n（Cholesky要求方阵，m≠n返回ACL_ERROR_INVALID_PARAM）。
    - n取值范围为[1, 8192]。
    - uplo仅支持'U'（A = UᵀU）与'L'（A = LLᵀ），其他取值返回ACL_ERROR_INVALID_PARAM。
    - lda >= n且lda <= 16384（kernel以uint16_t字节计数承载行间隙）；只读写uplo指定的三角，另一三角与padding保持不变。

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
  bash build.sh --soc=ascend910b --ops=spotrf --run # 请按实际机型替换 --soc：Atlas A2 用 ascend910b，Atlas A3 用 ascend910_93；--run 可选，用于执行测试样例
  ```
  冒烟用例已迁入声明式框架（`tests/spotrf/st/cases.json` + `st/golden.py`），生成、执行与
  精度判定统一由 runner 驱动。如需手动测试其他方阵大小或上三角模式，在 `st/cases.json` 中
  增补用例（或 `--case` 选择已有用例）后执行：
  ```bash
  python3 tests/common/solver_smoke/runner.py --op spotrf --build build --soc ascend910b3
  ```
  > **运行前提**：runner 在仓库根目录的暂存布局下生成数据并执行测试二进制；测试二进制以
  > `./tests/<op>/assets/data/...` 相对路径读写数据文件。

> **精度判定口径**：`st/cases.json` 中各输出声明 `strategy: residual`，以按 `n·‖A‖₁·eps32`
> 归一化的重构残差 1-范数为判据（`‖L·Lᵀ − A‖₁ / (n·‖A‖₁·eps32) ≤ 16`，LAPACK potrf 的后向误差界；附加对角正值与有限值三重检查）。判定实现见 `tests/common/solver_smoke/compare.py`。

> **确定性**：`st/golden.py` 固定 `np.random.RandomState(42)`——产物逐字节可复现。

执行结果如下，说明精度对比成功。
  ```bash
  [Success] Cholesky reconstruction matches the input
  ```
