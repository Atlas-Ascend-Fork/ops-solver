# Cholesky 求逆（COMPLEX64）

## 产品支持情况

| 产品 | 支持情况 |
| --- | --- |
| <term>Ascend 950PR/Ascend 950DT</term> | √ |
| 其他架构 | 本实现未提供 |

## 上下游接口

输入因子来自 [Cpotrf 分解](cpotrf.md)；基于因子求解见 [Cpotrs](cpotrs.md)；实数版见 [Spotri](spotri.md)。

## 功能说明

输入已经分解的三角因子，原地生成原矩阵逆的所选三角。

$$
A^{-1}=(LL^{H})^{-1}\quad\text{或}\quad (U^{H}U)^{-1}
$$

- 示例 \
    原始矩阵 $A_0$ 与 [Cgetrs 示例](cgetrs.md)同一矩阵（复数实部形式，Hermitian 正定），其下三角因子 L 与 [Cpotrs 示例](cpotrs.md)相同：
    ```
    [(2.0, 0.0), (0.0, 0.0),        (0.0, 0.0),         (0.0, 0.0)
     (1.5, 0.0), (1.32287566, 0.0), (0.0, 0.0),         (0.0, 0.0)
     (1.0, 0.0), (1.13389342, 0.0), (1.30930734, 0.0),  (0.0, 0.0)
     (0.5, 0.0), (0.94491118, 0.0), (1.09108945, 0.0),  (1.29099445, 0.0)]
    ```

    输入"uplo"为：ACLSOLVER_FILL_MODE_LOWER\
    输入"n"为：4\
    调用"aclsolverCpotri"算子后，\
    输出"A"的下三角为 $C=A_0^{-1}$ 的下三角（$C=(L^{-1})^{H}L^{-1}$）：
    ```
    [( 0.6, 0.0), ( 0.0, 0.0), ( 0.0, 0.0), ( 0.0, 0.0)
     (-0.5, 0.0), ( 1.0, 0.0), ( 0.0, 0.0), ( 0.0, 0.0)
     ( 0.0, 0.0), (-0.5, 0.0), ( 1.0, 0.0), ( 0.0, 0.0)
     ( 0.1, 0.0), ( 0.0, 0.0), (-0.5, 0.0), ( 0.6, 0.0)]
    ```

    另一侧三角按接口契约保持原内容。需要完整复数逆矩阵时，只将已输出的严格三角共轭复制到另一侧，即 $C_{ij}=\overline{C_{ji}}$，对角线保留。
    例如 LOWER 返回 $C_{21}=(-1+i)/4$ 时，应填入 $C_{12}=(-1-i)/4$。
    上例补全后的数值与 [Sgetri 示例](sgetri.md)的输出完全一致（$A_0 A_0^{-1}=I$，numpy 可复核）。

## 函数原型

```cpp
#include "cann_ops_solver.h"

aclsolverStatus_t aclsolverCpotri_bufferSize(aclsolverHandle_t handle, aclsolverFillMode_t uplo, int n,
    aclsolverFloatComplex* A, int lda, int* Lwork);

aclsolverStatus_t aclsolverCpotri(aclsolverHandle_t handle, aclsolverFillMode_t uplo, int n, aclsolverFloatComplex* A,
    int lda, aclsolverFloatComplex* Workspace, int Lwork, int* devInfo);

```

## 参数说明

| 参数 | 方向与位置 | 说明 |
| --- | --- | --- |
| handle | 输入 / host | 由 aclsolverCreate 创建；使用其绑定的调用方 stream。 |
| uplo | 输入 / host | ACLSOLVER_FILL_MODE_LOWER 或 ACLSOLVER_FILL_MODE_UPPER。 |
| n | 输入 / host | int，矩阵阶数，0≤n≤4096。 |
| A | 输入/输出 / device | 列主序 aclsolverFloatComplex 矩阵，读取并写入所选三角；每元素 8 字节。 |
| lda | 输入 / host | int，A 的相邻两列起点间距，以复数元素计，介于 max(1,n) 与 16384 之间（含端点），超限返回 ACLSOLVER_STATUS_INVALID_VALUE；填充区保持不变。 |
| Workspace | 输入 / device | 调用方分配的工作区；实际元素数至少为查询返回的 Lwork。 |
| Lwork | 查询输出 / host；计算输入 / host | int，工作区大小，以 aclsolverFloatComplex 元素计；不是字节数。 |
| devInfo | 输出 / device | 一个 int；异步写入，在调用 stream 完成后读取。 |

## 约束与状态

矩阵采用列主序。LOWER 使用 L，UPPER 使用 U；未选择的三角不参与数学计算。只对所选三角承诺计算结果，lda 填充区保持不变。补全完整逆矩阵时，另一侧应使用对应共轭转置值（Hermitian 逆），不能直接复制所选三角。

计算在调用方 stream 上异步执行；查询接口不启动设备任务。调用方应等待 stream 完成后读取输出，并先销毁 handle，再销毁 stream。

返回值使用 aclsolverStatus_t，全集见[公共约定](cholesky.md#接口公共约定)。成功为 ACLSOLVER_STATUS_SUCCESS；句柄为空返回 ACLSOLVER_STATUS_NOT_INITIALIZED（复数族口径，区别于实数族的 HANDLE_IS_NULLPTR）；非 Ascend 950 构建返回 ACLSOLVER_STATUS_ARCH_MISMATCH；参数非法为 ACLSOLVER_STATUS_INVALID_VALUE；info 设备范围校验的指针属性/区间查询失败为 ACLSOLVER_STATUS_INTERNAL_ERROR（#670）；线程级启动错误为 ACLSOLVER_STATUS_EXECUTION_FAILED；内部工作区分配失败为 ACLSOLVER_STATUS_ALLOC_FAILED。失败路径提供主机 ERROR 日志。分配、初始化或执行失败时 info 未定义，不可用 info=0 判成功。

先检查 host 返回状态；SUCCESS 且 stream 成功完成后，info=0 表示成功；非法参数且 handle、stream、info 有效时，负值为错误参数的一基位置，不计 handle。分解时正值为最早失败主子式索引；求逆时正值为首个非法对角元素的一基索引（实部非正、虚部非零，或实部/虚部非有限）；求解仅报告参数错误。

空规模允许无需读取的矩阵地址为空，但仍要求 lda 至少为 1，以及可写 info。

先调用对应 bufferSize 查询，再分配 Lwork×sizeof(aclsolverFloatComplex) 字节；查询接口不读 A，允许传 nullptr（两段式用法可在分配 A 之前先查询，与 sgeqrf 等接口的 bufferSize 口径一致）；查询的 Lwork 为主机输出指针，计算的 Workspace 为设备地址。

## 调用说明

原生入口：[tests/cpotri/cpotri_test.cpp](../../tests/cpotri/cpotri_test.cpp)。公开 C API 的完整调用流程由[共享 runner](../../tests/utils/cholesky/fixture_runner.cpp) 中的 `InvokeFixture()` 和 `RunCase()` 实现，包含 workspace 查询、stream 等待及输出读取。

```bash
bash build.sh --soc=ascend950 --ops=cpotri --run
```

标准入口、CPU 参考、padding 和确定性校验见[测试指导](../../tests/utils/cholesky/README.md)。所有接口共用的布局、生命周期和 info 约束见[共享说明](cholesky.md)。
