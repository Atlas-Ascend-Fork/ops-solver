## Sgetrs算子实现

## 概述

Solver Sgetrs算子实现。

## 支持的产品

- Atlas A3 训练系列产品/Atlas A3 推理系列产品
- Atlas A2 训练系列产品/Atlas A2 推理系列产品

## 目录结构介绍

```
├── sgetrs
│   ├── CMakeLists.txt      // 编译工程文件
│   ├── README.md           // 说明文档
│   ├── sgetrs_test.cpp     // 算子调用样例
│   ├── ut                  // Host 单元测试目录
│   └── st                  // 声明式冒烟用例目录
│       ├── cases.json      // 用例参数 + accuracy 精度声明
│       └── golden.py       // 数值构造与 CPU 参考
```

## 算子描述

- 算子功能：
    Sgetrs算子利用Sgetrf算子计算得到的LU分解结果求解线性方程组。
    `trans`为0时求解$A \cdot X = B$；`trans`为1时求解$A^T \cdot X = B$。
    其中$A$为方阵（$n \times n$阶），$B$为右手边矩阵（$n \times nrhs$阶），$X$为解矩阵。

- 算子规格：
    <table>
        <tr>
            <td rowspan="1" align="center">算子类型(OpType)</td>
            <td colspan="5" align="center">Sgetrs</td>
        </tr>
        <tr>
            <td rowspan="9" align="center">算子输入</td>
            <td align="center">name</td>
            <td align="center">shape</td>
            <td align="center">data type</td>
            <td align="left">Description</td>
            <td align="center">format</td>
        </tr>
        <tr>
            <td align="center">trans</td>
            <td align="center">[1]</td>
            <td align="center">INT32</td>
            <td align="left">指定求解类型（0: AX=B, 1: AᵀX=B）</td>
            <td align="center">\</td>
        </tr>
        <tr>
            <td align="center">n</td>
            <td align="center">[1]</td>
            <td align="center">INT64</td>
            <td align="left">矩阵A的阶数</td>
            <td align="center">\</td>
        </tr>
        <tr>
            <td align="center">nrhs</td>
            <td align="center">[1]</td>
            <td align="center">INT64</td>
            <td align="left">右端项矩阵B的列数</td>
            <td align="center">\</td>
        </tr>
        <tr>
            <td align="center">A</td>
            <td align="center">[n, n]</td>
            <td align="center">FLOAT32</td>
            <td align="left">按行主序存储的packed LU因子，逻辑元素A(r, c)位于A[r * lda + c]；getrf输出为列主序，复用时需重排</td>
            <td align="center">ND</td>
        </tr>
        <tr>
            <td align="center">lda</td>
            <td align="center">[1]</td>
            <td align="center">INT64</td>
            <td align="left">A的leading dimension（通常为n）</td>
            <td align="center">\</td>
        </tr>
        <tr>
            <td align="center">ipiv</td>
            <td align="center">[n]</td>
            <td align="center">INT32</td>
            <td align="left">LU分解得到的pivot信息</td>
            <td align="center">ND</td>
        </tr>
        <tr>
            <td align="center">B</td>
            <td align="center">[n, nrhs]</td>
            <td align="center">FLOAT32</td>
            <td align="left">右端项矩阵B（输入时为B，输出时被覆盖为X）</td>
            <td align="center">ND</td>
        </tr>
        <tr>
            <td align="center">ldb</td>
            <td align="center">[1]</td>
            <td align="center">INT64</td>
            <td align="left">B的leading dimension（通常为nrhs）</td>
            <td align="center">\</td>
        </tr>
        <tr>
            <td rowspan="2" align="center">算子输出</td>
            <td align="center">X</td>
            <td align="center">[n, nrhs]</td>
            <td align="center">FLOAT32</td>
            <td align="left">方程AX=B（trans=0）或AᵀX=B（trans=1）的解（结果覆盖B）</td>
            <td align="center">ND</td>
        </tr>
        <tr>
            <td align="center">info</td>
            <td align="center">[1]</td>
            <td align="center">INT32</td>
            <td align="left">执行状态信息（0表示成功）</td>
            <td align="center">\</td>
        </tr>
        <tr>
            <td rowspan="1" align="center">核函数名</td>
            <td colspan="5" align="center">sgetrs_kernel</td>
        </tr>
    </table>


- 算子约束：
    - 输入矩阵A必须为aclsolverSgetrf分解得到的packed LU因子，并按行主序传入：A(r, c)位于A[r * lda + c]。aclsolverSgetrf输出Device列主序因子；复用该结果时，须先复制到Host，再按逻辑坐标重排为行主序（A_sgetrs[r * lda + c] = A_sgetrf[c * lda_rf + r]），不能直接传入列主序缓冲区。
    - ipiv必须为aclsolverSgetrf输出的pivot信息（1-based行号，取值须在[1, n]，非法值返回ACL_ERROR_INVALID_PARAM且info置-4）。
    - A、ipiv、B、info 均为 Host 内存；接口内部搬运至 Device 计算，返回前将解 X 写回 B（详见 docs/zh/sgetrs.md）。
    - n、nrhs取值范围均为[1, 8192]；lda >= n且lda - n <= 16383；ldb >= nrhs且ldb - nrhs <= 16383（kernel以uint16_t字节计数承载行间隙）。
    - trans仅支持0（AX=B）与1（AᵀX=B），其他取值返回ACL_ERROR_INVALID_PARAM。
    - 当前仅支持FLOAT32数据类型。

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
  bash build.sh --soc=ascend910b --ops=sgetrs --run # 请按实际机型替换 --soc：Atlas A2 用 ascend910b，Atlas A3 用 ascend910_93；--run 可选，用于执行测试样例
  ```

> **运行方式**：冒烟用例已迁入声明式框架（`st/cases.json` + `st/golden.py`），`build.sh --run` 会经由 `tests/common/solver_smoke/runner.py` 生成数据（`tests/sgetrs/assets/data/`）、执行并判定。手动运行：
>
> ```bash
> python3 tests/common/solver_smoke/runner.py --op sgetrs --build build --soc ascend910b
> ```
>
> 测试二进制以 `./tests/sgetrs/assets/data/...` 仓库根相对路径读写数据文件，直接运行须在**仓库根目录**下执行。

> **精度判定口径**：`st/cases.json` 声明套件级 `accuracy`（`strategy: relative`，`rtol = 1e-3` 相对参考解最大模的误差阈值、`mismatch_rate = 1e-4` 错误元素占比上限），与存量 `verify_result.py` 的 eps 双条件口径（eps = 1e-3、error_tol = 1e-4）对齐，判定实现见 `tests/common/solver_smoke/compare.py`。

> **确定性**：`st/golden.py` 固定 `np.random.RandomState(149)`。同一环境和参数下可复现本样例数据。脚本先增强对角并打乱行，再用 SciPy 生成对应的 LU 因子和主元（1-based `W_gm.bin`），不能把 GETRF 独立样例的分解输出直接当作本样例的输入。

> **trans 多档覆盖（issue #637）**：测试二进制按文档承诺的 trans 取值逐档执行（实数 0：AX=B、1：AᵀX=B），每档执行前从备份恢复右端项 B；输出按档落盘 `assets/data/output/X_gm.bin`（trans=0）与 `assets/data/output/X_gm_trans1.bin`（trans=1）。声明式 runner 对 `cases.json` 声明的每个输出逐档比对 CPU 参考解（`scipy.linalg.lu_solve` 按档求解），任一档输出缺失或失配即判失败。

执行结果如下，说明精度对比成功。
  ```bash
  [Success] Case accuracy verification passed.
  ```
