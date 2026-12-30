# Cholesky 求解（COMPLEX64）

## 产品支持情况

| 产品 | 支持情况 |
| --- | --- |
| <term>Ascend 950PR/Ascend 950DT</term> | √ |
| 其他架构 | 本实现未提供 |

## 上下游接口

输入因子来自 [Cpotrf 分解](cpotrf.md)；求逆见 [Cpotri](cpotri.md)；实数版见 [Spotrs](spotrs.md)。

## 功能说明

输入已经分解的三角因子，保持 A 不变，原地将 B 更新为 X。调用前需完成 Cholesky 分解；本接口不包含前置分解。

$$
A_0X=B,\quad A_0=LL^{H}\ \text{或}\ U^{H}U
$$

其中，$A_0$ 是原始系数矩阵，参数 `A` 保存对应的 Cholesky 因子 `L` 或 `U`。

- 示例 \
    原始矩阵 $A_0$ 与 [Cgetrs 示例](cgetrs.md)同一矩阵（复数实部形式，Hermitian 正定）：
    ```
    [(4.0, 0.0), (3.0, 0.0), (2.0, 0.0), (1.0, 0.0)
     (3.0, 0.0), (4.0, 0.0), (3.0, 0.0), (2.0, 0.0)
     (2.0, 0.0), (3.0, 0.0), (4.0, 0.0), (3.0, 0.0)
     (1.0, 0.0), (2.0, 0.0), (3.0, 0.0), (4.0, 0.0)]
    ```

    输入"A"为其 Cpotrf 分解得到的下三角因子 L：
    ```
    [(2.0, 0.0), (0.0, 0.0),        (0.0, 0.0),         (0.0, 0.0)
     (1.5, 0.0), (1.32287566, 0.0), (0.0, 0.0),         (0.0, 0.0)
     (1.0, 0.0), (1.13389342, 0.0), (1.30930734, 0.0),  (0.0, 0.0)
     (0.5, 0.0), (0.94491118, 0.0), (1.09108945, 0.0),  (1.29099445, 0.0)]
    ```

    输入"uplo"为：ACLSOLVER_FILL_MODE_LOWER\
    输入"n"为：4\
    输入"nrhs"为：1\
    输入"B"为：
    ```
    [(10.0, 0.0)
     (8.0, 0.0)
     (8.0, 0.0)
     (10.0, 0.0)]
    ```

    调用"aclsolverCpotrs"算子后，\
    输出"B"为求解结果（$A_0 X=B$ 的解，与 [Cgetrs 示例](cgetrs.md)一致）：
    ```
    [(3.0, 0.0)
     (-1.0, 0.0)
     (-1.0, 0.0)
     (3.0, 0.0)]
    ```

    上述数值满足 $L L^{H}=A_0$ 与 $A_0 X=B$（numpy/scipy 可复核）。

## 函数原型

```cpp
#include "cann_ops_solver.h"

aclsolverStatus_t aclsolverCpotrs(aclsolverHandle_t handle, aclsolverFillMode_t uplo, int n, int nrhs,
    const aclsolverFloatComplex* A, int lda, aclsolverFloatComplex* B, int ldb, int* devInfo);

```

## 参数说明

| 参数 | 方向与位置 | 说明 |
| --- | --- | --- |
| handle | 输入 / host | 由 aclsolverCreate 创建；使用其绑定的调用方 stream。 |
| uplo | 输入 / host | ACLSOLVER_FILL_MODE_LOWER 或 ACLSOLVER_FILL_MODE_UPPER；必须与生成 `A` 中因子的 Cholesky 分解调用一致。 |
| n | 输入 / host | int，矩阵阶数，0≤n≤4096；超限返回 `ACLSOLVER_STATUS_INVALID_VALUE`。 |
| nrhs | 输入 / host | int，0≤nrhs≤128；超限返回 `ACLSOLVER_STATUS_INVALID_VALUE` 并写 `devInfo` = -3；n=0 或 nrhs=0 为空问题。 |
| A | 输入 / device | 列主序 aclsolverFloatComplex 因子矩阵，所选三角存放 `L` 或 `U`；元素由 FP32 real、imag 组成。求解时保持全部字节不变。 |
| lda | 输入 / host | int，A 的相邻两列起点间距，以复数元素计，介于 max(1,n) 与 16384 之间（含端点），超限返回 ACLSOLVER_STATUS_INVALID_VALUE；填充区保持不变。 |
| B | 输入/输出 / device | n×nrhs 的设备矩阵地址；列主序 COMPLEX64，原地更新为解。 |
| ldb | 输入 / host | int，B 的列间距，以复数元素计，介于 max(1,n) 与 16384 之间（含端点），超限返回 ACLSOLVER_STATUS_INVALID_VALUE；填充区保持不变。 |
| devInfo | 输出 / device | 一个 int；异步写入，在调用 stream 完成后读取。 |

## 约束与状态

矩阵采用列主序。uplo 仅选择输入因子的三角：LOWER 读取 L，UPPER 读取 U。求解结果写入 B 的完整 n×nrhs 逻辑区域，lda/ldb 填充区保持不变。

计算在调用方 stream 上异步执行；查询接口不启动设备任务。调用方应等待 stream 完成后读取输出，并先销毁 handle，再销毁 stream。

返回值使用 aclsolverStatus_t，全集见[公共约定](cholesky.md#接口公共约定)。成功为 ACLSOLVER_STATUS_SUCCESS；句柄为空返回 ACLSOLVER_STATUS_NOT_INITIALIZED（复数族口径，区别于实数族的 HANDLE_IS_NULLPTR）；非 Ascend 950 构建返回 ACLSOLVER_STATUS_ARCH_MISMATCH；参数非法为 ACLSOLVER_STATUS_INVALID_VALUE；info 设备范围校验的指针属性/区间查询失败为 ACLSOLVER_STATUS_INTERNAL_ERROR（#670）；线程级启动错误为 ACLSOLVER_STATUS_EXECUTION_FAILED；内部工作区分配失败为 ACLSOLVER_STATUS_ALLOC_FAILED。失败路径提供主机 ERROR 日志。分配、初始化或执行失败时 info 未定义，不可用 info=0 判成功。

先检查 host 返回状态；SUCCESS 且 stream 成功完成后，info=0 表示成功；非法参数且 handle、stream、info 有效时，负值为错误参数的一基位置，不计 handle。分解时正值为最早失败主子式索引；求逆时正值为首个非法对角元素的一基索引（实部非正、虚部非零或实部/虚部非有限）；求解仅报告参数错误。

A 必须是有效的 Cholesky 因子。正定性由前置分解验证，求解接口不重新执行分解。

内部工作区按 handle、stream 复用，扩容保留旧块至 handle 销毁；其 stream 必须存活至销毁完成。

n 或 nrhs 为 0 时，A 和 B 可以为空，但 lda 和 ldb 仍须介于 max(1,n) 与 16384 之间（含端点），超限返回 ACLSOLVER_STATUS_INVALID_VALUE，且 devInfo 必须可写。

## 调用说明

原生入口：[tests/cpotrs/cpotrs_test.cpp](../../tests/cpotrs/cpotrs_test.cpp)。公开 C API 的完整调用流程由[共享 runner](../../tests/utils/cholesky/fixture_runner.cpp) 中的 `InvokeFixture()` 和 `RunCase()` 实现，包含 workspace 查询、stream 等待及输出读取。

### 调用示例

`dFactor` 必须是 `aclsolverCpotrf` 成功生成的因子，并使用相同的 `uplo`。
`dB` 按列主序存放 `n×nrhs` 个右端项，`ldb` 可与 `lda` 不同。

例如，对
$A_0=\begin{bmatrix}4&1\\1&3\end{bmatrix}$，下三角分解得到
$L=\begin{bmatrix}2&0\\0.5&\sqrt{11}/2\end{bmatrix}$。
当 `uplo=ACLSOLVER_FILL_MODE_LOWER`、`n=2`、`nrhs=1`、`lda=2`、`ldb=3`，
且 B 的有效列为 `[5, 7]^T` 时，求解后有效列为
$X=[8/11,23/11]^T$；B 每列第 3 个填充元素保持不变。

```cpp
Check(aclsolverCpotrs(handle, uplo, n, nrhs, dFactor, lda, dB, ldb, dInfo));
Check(aclrtSynchronizeStream(stream));
int info = -1;
Check(aclrtMemcpy(&info, sizeof(info), dInfo, sizeof(info), ACL_MEMCPY_DEVICE_TO_HOST));
```

流同步后，`info==0` 表示 `dB` 保存解 `X`，`dFactor` 保持不变。

```bash
bash build.sh --soc=ascend950 --ops=cpotrs --run
```

标准入口、CPU 参考、padding 和确定性校验见[测试指导](../../tests/utils/cholesky/README.md)。所有接口共用的布局、生命周期和 info 约束见[共享说明](cholesky.md)。
