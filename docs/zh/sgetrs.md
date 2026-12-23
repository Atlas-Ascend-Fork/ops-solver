# Sgetrs

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Atlas 200I/500 A2 推理产品</term>    |     ×    |
|  <term>Atlas 推理系列产品</term>    |     ×    |
|  <term>Atlas 训练系列产品</term>    |     ×    |
|  <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>   |     √    |
|  <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>     |     √    |
|  <term>Ascend 950PR/Ascend 950DT</term>   |     ×    |


## 上下游接口

Sgetrs 的输入为 Host 行主序 LU 因子和对应主元。仓内 Sgetrs 样例在 Atlas A2/A3 上运行，而 [Sgetrf](sgetrf.md) 与 [Sgetri](sgetri.md) 样例在 Ascend 950 上验证，三者没有同一机型的样例流程。在 A2/A3 上可在 Host 侧自行准备符合接口约定的紧凑 LU 因子及对应的 1-based 行交换索引。从已验证的 950 环境导入 Sgetrf 结果时，先取回因子和主元，再按 `luHost[r * ldaHost + c] = luColumnMajor[c * ldaDevice + r]` 将因子重排为 Host 行主序。

## 功能说明

- 接口功能\
    aclsolverSgetrs：利用LU分解结果求解实数线性方程组。

- 计算公式

    当`trans`为0时：
    $$
    A \cdot X = B
    $$

    当`trans`为1时：
    $$
    A^T \cdot X = B
    $$

    其中公式中的$A$为分解前的$n \times n$阶实数系数矩阵，$X$为解，$B$为输入的右端项。调用时参数 `A` 传入紧凑存储的 LU 因子，`ipiv` 传入对应的主元索引。

- 示例 \
    输入"A"为经过LU分解后的矩阵：
    ```
    [4.0, 3.0, 2.0, 1.0
     0.75, 1.75, 1.5, 1.25
     0.5, 0.4286, 2.0, 2.0
     0.25, 0.2857, 0.5, 2.0]
    ```

    输入"ipiv"为：
    ```
    [1, 2, 3, 4]
    ```

    输入"B"为：
    ```
    [10.0
      8.0
      8.0
     10.0]
    ```

    输入"trans"为：0\
    输入"n"为：4\
    输入"nrhs"为：1\
    调用"aclsolverSgetrs"算子后，\
    输出"B"为求解结果：
    ```
    [ 2.9107
      -0.4821
      -1.5893
      2.9821]
    ```


## 函数原型

- 函数定义
    ```
    aclError aclsolverSgetrs(
        aclsolverHandle_t handle,
        const uint64_t trans,
        const int64_t n,
        const int64_t nrhs,
        float *A,
        const int64_t lda,
        int32_t *ipiv,
        float *B,
        const int64_t ldb,
        int32_t *info);
    ```

- 参数说明：
    <table>
    <tr>
        <td align="center">参数名</td>
        <td align="center">输入输出</td>
        <td align="center">描述</td>
    </tr>
    <tr>
        <td align="center">handle</td>
        <td align="center">输入</td>
        <td align="left">solver handle，通过aclsolverCreate创建，且须先通过aclsolverSetStream绑定非空stream（优先于其余参数与ipiv校验；未绑定或取流失败时直接返回错误，不修改info）</td>
    </tr>
    <tr>
        <td align="center">trans</td>
        <td align="center">输入</td>
        <td align="left">矩阵运算类型。<br>0：求解A·X=B。<br>1：求解A<sup>T</sup>·X=B。</td>
    </tr>
    <tr>
        <td align="center">n</td>
        <td align="center">输入</td>
        <td align="left">矩阵A的阶数</td>
    </tr>
    <tr>
        <td align="center">nrhs</td>
        <td align="center">输入</td>
        <td align="left">右端项矩阵B的列数</td>
    </tr>
    <tr>
        <td align="center">A</td>
        <td align="center">输入</td>
        <td align="left">输入为按行主序存储的packed LU因子，逻辑元素A(r, c)位于A[r * lda + c]，位于Host内存（接口内部完成上/下板搬运）。<br>数据类型仅支持FLOAT32，数据格式支持ND，shape为[n, n]</td>
    </tr>
    <tr>
        <td align="center">lda</td>
        <td align="center">输入</td>
        <td align="left">A相邻逻辑行首元素间的偏移量，以FLOAT32元素计；lda >= n</td>
    </tr>
    <tr>
        <td align="center">ipiv</td>
        <td align="center">输入</td>
        <td align="left">紧凑 LU 因子对应的行交换索引，位于 Host 内存。使用 1-based 行号，取值在 [1, n]。<br>数据类型支持int32_t，数据格式支持ND，shape为[n, 1]</td>
    </tr>
    <tr>
        <td align="center">B</td>
        <td align="center">输入/输出</td>
        <td align="left">输入为按行主序存储的右端项矩阵B，输出为求解结果矩阵X；逻辑元素B(r, c)位于B[r * ldb + c]。位于Host内存（接口返回前将结果写回B）。<br>数据类型仅支持FLOAT32，数据格式支持ND，shape为[n, nrhs]，Host 缓冲区至少分配 n * ldb 个 FLOAT32 元素</td>
    </tr>
    <tr>
        <td align="center">ldb</td>
        <td align="center">输入</td>
        <td align="left">B相邻逻辑行首元素间的偏移量，以FLOAT32元素计；ldb >= nrhs</td>
    </tr>
    <tr>
        <td align="center">info</td>
        <td align="center">输出</td>
        <td align="left">求解结果信息，位于Host内存，成功完成时写入0，ipiv元素越界时写入-4，其他参数被拒绝时不修改<br>数据类型支持int32_t</td>
    </tr>
    </table>

- 算子约束：
  - 输入矩阵A必须为aclsolverSgetrf分解得到的packed LU因子，并按行主序传入：A(r, c)位于A[r * lda + c]。aclsolverSgetrf输出Device列主序因子；复用该结果时，须先复制到Host，再按逻辑坐标重排为行主序（A_sgetrs[r * lda + c] = A_sgetrf[c * lda_rf + r]），不能直接传入列主序缓冲区。
  - ipiv 必须为与输入 LU 因子对应的主元索引（1-based行号，取值须在[1, n]，非法值在设备下发前被拦截：返回ACL_ERROR_INVALID_PARAM且info置-4）。
  - 当前仅支持FLOAT32数据类型。
  - A、ipiv、B、info 均为 Host 内存；接口内部搬运至 Device 计算，返回前将解 X 写回 B（与本仓其余 dense solver 接口的 Device 缓冲契约不同，详见头文件中 aclsolverSgetrs 的契约注释）。
  - n、nrhs取值范围均为[1, 8192]，超出返回ACL_ERROR_INVALID_PARAM。
  - lda >= n且lda - n <= 16383；ldb >= nrhs且ldb - nrhs <= 16383（kernel以uint16_t字节计数承载行间隙）。

- 调用实现

    使用内核调用符<<<>>>调用核函数。

## 返回值

| 返回 | 含义 |
| --- | --- |
| `ACL_SUCCESS` | 调用成功；`info` 写入 0 |
| `ACL_ERROR_INVALID_PARAM` | handle 未绑定 stream 或 handle、trans、n、nrhs、lda、ldb、`ipiv`、`info` 等参数非法（入口先校验 handle 与 stream）；`ipiv` 元素越界时写入 `info = -4`，其他参数被拒绝时不修改 `info` |
| `ACL_ERROR_RT_FEATURE_NOT_SUPPORT` | 设备 AI Core 核数查询为 0（当前环境不支持） |
| 其他错误码 | 流查询及 `aclrtMalloc`、`aclrtMemcpy`、`aclrtSynchronizeStream` 等运行时调用失败时，返回对应的错误码。 |

## 调用示例

- 完整代码示例：[aclsolverSgetrs线性方程组求解示例](../../tests/sgetrs/sgetrs_test.cpp)
- 核心调用步骤：

    ```
    #include <vector>
    #include <cstdio>
    #include "acl/acl.h"
    #include "cann_ops_solver.h"

    #define CHECK_RET(cond, return_expr) \
        do {                            \
            if (!(cond)) {              \
                return_expr;            \
            }                           \
        } while (0)

    #define LOG_PRINT(message, ...) \
        std::printf(message, ##__VA_ARGS__)

    int32_t main()
    {
        // 固定写法，acl初始化
        int32_t deviceId = 0;
        aclrtStream stream = nullptr;
        aclInit(nullptr);
        aclrtSetDevice(deviceId);
        aclrtCreateStream(&stream);

        // 创建solver handle并设置stream
        aclsolverHandle_t handle = nullptr;
        aclsolverCreate(&handle);
        aclsolverSetStream(handle, stream);

        // 构造输入数据
        int64_t n = 2;
        int64_t nrhs = 1;
        size_t aMatrixFileSize = n * n * sizeof(float);
        size_t bMatrixFileSize = n * nrhs * sizeof(float);

        float* A;
        float* B;
        aclrtMallocHost((void**)(&A), aMatrixFileSize);
        aclrtMallocHost((void**)(&B), bMatrixFileSize);

        // Host 行主序的紧凑 LU 因子和对应右端项。
        A[0] = 4.0f;
        A[1] = 5.0f;
        A[2] = 0.25f;
        A[3] = 0.75f;
        B[0] = 5.0f;
        B[1] = 14.0f;

        int32_t *ipiv = new int32_t[n]{2, 2};  // 1-based 主元，第 1、2 行交换。
        int32_t infoVal = 0;
        int32_t *info = &infoVal;

        // 调用 aclsolverSgetrs
        auto ret = aclsolverSgetrs(handle, 0, n, nrhs, A, n, ipiv, B, nrhs, info);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclsolverSgetrs failed. ERROR: %d\n", ret); return ret);

        // B[0] = 1，B[1] = 2。

        // 释放资源
        delete[] ipiv;
        aclrtFreeHost(A);
        aclrtFreeHost(B);
        aclsolverDestroy(handle);
        aclrtDestroyStream(stream);
        aclrtResetDevice(deviceId);
        aclFinalize();

        return 0;
    }
    ```
