# Spotri

## 产品支持情况

| 产品 | 是否支持 |
|:---|:---:|
| Atlas 200I/500 A2 推理产品、Atlas 推理系列产品、Atlas 训练系列产品 | × |
| Atlas A2 训练系列产品/Atlas A2 推理系列产品 | × |
| Atlas A3 训练系列产品/Atlas A3 推理系列产品 | × |
| Ascend 950PR | √ |
| Ascend 950DT | √ |

## 上下游接口

输入因子来自 [Spotrf 分解](spotrf.md)；基于因子求解见 [Spotrs](spotrs.md)；复数版见 [Cpotri](cpotri.md)。

## 功能说明

`aclsolverSpotri` 根据 Cholesky 因子计算原始对称正定矩阵的逆矩阵：

$$
C=A_0^{-1},\qquad A_0=L L^T\ \text{或}\ A_0=U^T U.
$$

参数 A 输入为 [Spotrf](spotrf.md#ascend-950-接口) 等分解得到的 L 或 U，原地返回 C 的同侧三角。
另一三角和 padding 保持不变；需要完整逆矩阵时，调用者应将已输出三角镜像到另一侧。

- 示例 \
    原始矩阵 $A_0$ 与 [Sgetrf 示例](sgetrf.md)同一矩阵（对称正定），其下三角因子 L 与 [Spotrs 示例](spotrs.md)相同：
    ```
    [2.0,       0.0,       0.0,       0.0
     1.5,       1.32287566, 0.0,       0.0
     1.0,       1.13389342, 1.30930734, 0.0
     0.5,       0.94491118, 1.09108945, 1.29099445]
    ```

    输入"uplo"为：ACLSOLVER_FILL_MODE_LOWER\
    输入"n"为：4\
    调用"aclsolverSpotri"算子后，\
    输出"A"的下三角为 $C=A_0^{-1}$ 的下三角（$C=(L^{-1})^{T}L^{-1}$）：
    ```
    [ 0.6,  0.0,  0.0,  0.0
     -0.5,  1.0,  0.0,  0.0
      0.0, -0.5,  1.0,  0.0
      0.1,  0.0, -0.5,  0.6]
    ```

    上三角按接口契约保持原内容；将下三角镜像到上三角即得完整逆矩阵，
    其数值与 [Sgetri 示例](sgetri.md)的输出完全一致（$A_0 A_0^{-1}=I$，numpy 可复核）。

## 函数原型

```cpp
aclsolverStatus_t aclsolverSpotri_bufferSize(
    aclsolverHandle_t handle, aclsolverFillMode_t uplo,
    int n, float *A, int lda, int *Lwork);

aclsolverStatus_t aclsolverSpotri(
    aclsolverHandle_t handle, aclsolverFillMode_t uplo,
    int n, float *A, int lda, float *Workspace, int Lwork, int *devInfo);
```

## 参数说明

| 参数 | 输入/输出 | 内存位置及说明 |
|:---|:---:|:---|
| `handle` | 输入 | 由 `aclsolverCreate` 创建并关联计算流的句柄 |
| `uplo` | 输入 | `ACLSOLVER_FILL_MODE_LOWER` 或 `ACLSOLVER_FILL_MODE_UPPER`（枚举 0/1，仅此二值），指定输入因子和输出逆矩阵所在三角，须与分解时一致 |
| `n` | 输入 | 矩阵阶数，`0 <= n <= 4096` |
| `A` | 输入/输出 | Device FLOAT32，列主序 `A[i+j*lda]`，至少 `lda*n` 个元素；查询接口不修改 A |
| `lda` | 输入 | 相邻两列起始地址之间的 float 元素数，`max(1,n) <= lda <= 16384`，超限返回 `ACLSOLVER_STATUS_INVALID_VALUE` |
| `Lwork`（查询） | 输出 | Host `int*`，返回所需 float 元素个数 |
| `Workspace` | 输入 | Device FLOAT32 临时区，至少 `Lwork` 个元素 |
| `Lwork`（计算） | 输入 | 实际提供的 float 元素数 |
| `devInfo` | 输出 | Device `int*`，一个状态值；同步流后读取。<strong>不可为 nullptr</strong>（为空返回 `ACLSOLVER_STATUS_INVALID_VALUE`，devInfo 为第 7 个非 handle 参数） |

## 返回值

接口返回值见[公共约定](cholesky.md#接口公共约定)。
`devInfo=0` 表示成功；正值 `k` 表示输入因子首个非有限或非正对角的位置（从 1 开始），此时 A 保持不变。
负值按 `uplo,n,A,lda,Workspace,Lwork,devInfo` 编号，报告首个非法参数。
查询接口无 `devInfo`，参数错误仅通过返回值报告。

## 算子约束

- 输入须为有效的非奇异 Cholesky 因子，数据类型仅支持 FLOAT32。
- 非空计算始终需要 workspace，应独立调用本接口的 bufferSize，不能沿用 Spotrf 的查询值。
- `n=0` 时所需 workspace 为 0，允许 A 为空；仍须提供查询的 Host 输出指针或计算的 Device info。
- 查询接口不读 A，允许传 nullptr（两段式用法可在分配 A 之前先查询工作区尺寸，与 sgeqrf 等接口的 bufferSize 口径一致）；workspace、A、info 的有效存储不得重叠。
- workspace 和输入输出须保持有效直到关联计算流完成。

## 调用示例

完整代码见 [`cholesky_test.cpp`](../../tests/cholesky/cholesky_test.cpp)。
下面沿用样例的 `Check(int)`；`dFactor` 为成功分解后的 Device 因子，
`dInfo` 为 Device 标量，`handle` 已关联 `stream`。

```cpp
int lwork = 0;
Check(aclsolverSpotri_bufferSize(handle, uplo, n, dFactor, lda, &lwork));
float *workspace = nullptr;
if (lwork > 0) {
    Check(aclrtMalloc(reinterpret_cast<void **>(&workspace),
                      size_t(lwork) * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST));
}
Check(aclsolverSpotri(handle, uplo, n, dFactor, lda, workspace, lwork, dInfo));
Check(aclrtSynchronizeStream(stream));
int info = 0;
Check(aclrtMemcpy(&info, sizeof(info), dInfo, sizeof(info), ACL_MEMCPY_DEVICE_TO_HOST));
// info == 0 时，dFactor 的选定三角为原始矩阵逆矩阵的同侧三角。
if (workspace) Check(aclrtFree(workspace));
```

## 编译运行

在已完成[环境和依赖准备](../../tests/cholesky/README.md#编译运行)的 solver 仓根目录执行：

```bash
bash build.sh --soc=ascend950 --ops=cholesky --run
```

分解、求解、求逆与批量接口使用同一构建和标准调用样例。
