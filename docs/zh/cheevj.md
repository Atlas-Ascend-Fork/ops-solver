# Cheevj

本文介绍使用 Host 缓冲区的 `aclsolverCheevj`。Ascend 950（A5）的 Device 接口及工作区查询见 [aclsolverDnCheevj](dn_cheevj.md)。

## 产品支持情况

| 产品 | 是否支持 |
|:---|:---:|
| Atlas 200I/500 A2 推理产品 | × |
| Atlas 推理系列产品 | × |
| Atlas 训练系列产品 | × |
| Atlas A3 训练系列产品/Atlas A3 推理系列产品 | 开发中 |
| Atlas A2 训练系列产品/Atlas A2 推理系列产品 | √ |
| Ascend 950PR/Ascend 950DT | × |

## 功能说明

`aclsolverCheevj` 计算单精度复数 Hermitian 矩阵的特征值，并可选计算特征向量：

$$
A V = V \Lambda
$$

其中 $A$ 为 $n \times n$ 复数 Hermitian 矩阵，$\Lambda$ 为实数特征值组成的
对角矩阵，$V$ 为特征向量矩阵。

- `W` 按升序返回 $n$ 个单精度实数特征值。
- `jobz=ACLSOLVER_EIG_MODE_VECTOR` 时，`A` 原地返回按列存储的特征向量。
- 当数值求解成功（`info=0`）且 `jobz=ACLSOLVER_EIG_MODE_VECTOR` 时，返回的特征向量
  矩阵满足正交归一条件 $V^H V=I$；每一列的二范数为 1，列间内积为 0。
- `jobz=ACLSOLVER_EIG_MODE_NOVECTOR` 时，`A` 保持不变。
- `uplo` 指定只读取 `A` 的上三角或下三角，另一三角不参与计算。
- `A` 使用 column-major 布局，`lda` 为相邻两列起始位置之间的元素跨度。

## 函数原型

```cpp
aclError aclsolverCheevj(
    aclsolverHandle_t handle,
    aclsolverEigMode_t jobz,
    aclsolverFillMode_t uplo,
    const int64_t n,
    std::complex<float> *A,
    const int64_t lda,
    float *W,
    int32_t *info);
```

## 参数说明

| 参数 | 输入/输出 | 描述 |
|:---|:---:|:---|
| `handle` | 输入 | 由 `aclsolverCreate` 创建、并已通过 `aclsolverSetStream` 绑定**非空** stream 的 solver handle（必须；未绑定 stream 时返回 `ACL_ERROR_INVALID_PARAM`） |
| `jobz` | 输入 | 仅计算特征值，或同时计算特征值和特征向量；除枚举 `ACLSOLVER_EIG_MODE_NOVECTOR/VECTOR` 外，字符 `'N'`/`'V'` 转换为枚举值同样被接受 |
| `uplo` | 输入 | 指定读取 `A` 的上三角或下三角；除枚举 `ACLSOLVER_FILL_MODE_LOWER/UPPER` 外，字符 `'L'`/`'U'` 转换为枚举值同样被接受 |
| `n` | 输入 | 非负矩阵阶数；`n = 0` 直接成功返回并写 `info = 0`（不访问 `A`/`W`）；可执行规模由主机和设备可用内存决定 |
| `A` | 输入/输出 | **Host 内存**缓冲：接口内部搬运至 Device（或按分发走 Host 回退）计算，返回前将特征向量写回；COMPLEX64、column-major；向量模式下原地输出特征向量 |
| `lda` | 输入 | leading dimension，满足 `lda >= max(1, n)` |
| `W` | 输出 | **Host 内存**输出，长度为 `n` 的 FLOAT32 升序特征值 |
| `info` | 输出 | **Host 内存**输出：`0` 表示成功；负值表示参数非法（`-2` jobz、`-3` uplo、`-4` n、`-5` A、`-6` lda、`-7` W）；`-8` 为 kernel 侧 workspace 未分配的保留标记；`-9` Host 回退超出宿主内存预算、`-10` Host 分配失败、`-11` 其他宿主侧异常；正值表示数值求解未完成 |

## 返回值

函数返回 `aclError`（区别于本仓 950 C API 的 `aclsolverStatus_t`）：

- `ACL_SUCCESS`：调用完成（包括数值失败经 `info` 正值上报的情形）；
- `ACL_ERROR_INVALID_PARAM`：Host 侧参数校验失败（`info` 为 `-2`～`-7`，定位参数位置，`handle` 计入 1-based 编号，为第 1 个参数），
  `handle` 为空或未绑定 stream（此时 `info` 为 `0`：该值**不代表成功**，仅因参数校验先写入了 0，须以返回码为准），
  或 Host 回退超出宿主内存预算（`info = -9`，非参数位置——预算上界见"数值计算执行路径"）；
- `ACL_ERROR_INTERNAL_ERROR`：Host 分配失败（`info = -10`）、其他宿主侧异常（`info = -11`）
  或设备资源查询/执行内部错误。

返回成功不代表特征分解数值成功：`info`、`W` 与特征向量均为 Host 输出，接口返回前已完成 stream 同步并写回，调用方无需再同步 stream，返回后直接读取 `info` 判定；反之 `info = 0` 也不代表调用成功（如 handle 未绑定 stream 时返回 `ACL_ERROR_INVALID_PARAM` 而 `info` 为 0），判定时须同时检查返回码；
`-9` 不是参数位置编号，不应按 `-i` 参数定位规则解读。

枚举定义：

```cpp
typedef enum {
    ACLSOLVER_EIG_MODE_NOVECTOR = 0,
    ACLSOLVER_EIG_MODE_VECTOR = 1
} aclsolverEigMode_t;

typedef enum {
    ACLSOLVER_FILL_MODE_LOWER = 0,
    ACLSOLVER_FILL_MODE_UPPER = 1
} aclsolverFillMode_t;
```

## 算子约束

- 输入矩阵必须为复数 Hermitian 矩阵。
- 数据类型仅支持 COMPLEX64 输入和 FLOAT32 特征值输出。
- 向量模式的成功结果（`info=0`）返回正交归一的特征向量矩阵；该条件同时适用于
  `uplo=UPPER` 和 `uplo=LOWER`，并适用于不同特征值及重复或数值上接近的特征值。
- `n=0` 时允许 `A` 和 `W` 为空，接口直接成功返回。
- 接口不设置固定矩阵阶数上限；内存或设备索引资源不足时返回错误。
- 调用返回 `ACL_SUCCESS` 后仍应检查 `info` 是否为 `0`。

## 数值计算执行路径

本接口包含AI Core内核和Host CPU数值计算分支，并非所有输入都在AI Core完成特征分解。
当前实现按矩阵结构、阶数和输入幅值选择路径：例如对角矩阵和2×2块对角矩阵由Host处理；
部分小阶、三对角或大幅值输入走Host Jacobi/Householder求解；固定形状或padding路径使用
设备内核，并可在数值检查后回退Host求解。具体分发条件见
[`src/cheevj/arch22/cheevj_host.cpp`](../../src/cheevj/arch22/cheevj_host.cpp)中的`CheevjDispatch`及其辅助函数。

Host数值计算分支不代表完整公共接口无需设备环境即可运行。调用仍须满足配套CANN/ACL环境、
handle和内存约束；设备路径及设备执行后的Host回退可能包含ACL设备内存传输和同步。
产品支持范围仍以本页“产品支持情况”为准。

## 调用示例

完整测试入口见
[`tests/cheevj/cheevj_test.cpp`](../../tests/cheevj/cheevj_test.cpp)。

```cpp
#include <complex>
#include <vector>

#include "acl/acl.h"
#include "cann_ops_solver.h"

// handle 由 aclsolverCreate 创建，并须已通过 aclsolverSetStream 绑定 stream（必须：未绑定 stream 时接口返回 ACL_ERROR_INVALID_PARAM）。
void RunCheevj(aclsolverHandle_t handle)
{
    int64_t n = 8;
    std::vector<std::complex<float>> a(n * n);
    std::vector<float> w(n);
    int32_t info = 0;

    // 按 column-major 填充 a 的指定三角区域。
    aclError status = aclsolverCheevj(
        handle,
        ACLSOLVER_EIG_MODE_VECTOR,
        ACLSOLVER_FILL_MODE_LOWER,
        n,
        a.data(),
        n,
        w.data(),
        &info);
    if (status != ACL_SUCCESS || info != 0) {
        return;
    }
}
```

构建、契约测试、完整正确性门禁和性能测试命令见
[`tests/cheevj/README.md`](../../tests/cheevj/README.md)。
