# Sgeqrf

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Atlas 200I/500 A2 推理产品</term>    |     ×    |
|  <term>Atlas 推理系列产品</term>    |     ×    |
|  <term>Atlas 训练系列产品</term>    |     ×    |
|  <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>   |     ×    |
|  <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>     |     ×    |
|  <term>Ascend 950PR/Ascend 950DT</term>   |     √    |


注：本算子的 kernel 位于`src/sgeqrf/arch35/`，仅在 SOC 为 ascend950 时参与编译（见`src/CMakeLists.txt`
的架构目录机制），其他产品不提供该接口的实现。实现与验证在<term>Ascend 950PR</term>上完成，
同架构的<term>Ascend 950DT</term>复用同一份 arch35 代码。

## 上下游接口

分解结果（Q 的 Householder 反射器 + R 因子）可用于 [Sorgqr 构造显式 Q](sorgqr.md)、[Sormqr 应用 Q](sormqr.md)与 [Sgels 最小二乘求解](sgels.md)；辅助接口见 [Xlarft](xlarft.md)。

## 功能说明

- 接口功能\
    aclsolverSgeqrf：对单精度实数矩阵做 QR 分解。

- 计算公式
    $$
    A = Q \cdot R
    $$
    其中 $A$ 为 $m \times n$ 阶单精度实数矩阵，$Q$ 为 $m \times m$ 正交矩阵，$R$ 为 $m \times n$ 上梯形矩阵（$m=n$ 时为上三角矩阵）。
    $Q$ 不显式输出，而是以 $k = \min(m, n)$ 个 Householder 反射子
    $H(i) = I - \tau_i v_i v_i^T$ 的形式给出，$Q = H(1) H(2) \cdots H(k)$。

- 示例 \
    输入"A"为（列主序，$m = n = 2$，$lda = 2$）：
    ```
    [ 3.0,  4.0
      4.0, -3.0]
    ```
    调用"aclsolverSgeqrf"算子后，\
    输出"A"中行索引不大于列索引的元素构成 $R$，对角线下方存放反射子 $v$ 的非对角分量（对角上的 1 隐含不存）。当 $m<n$ 时，第 $m$ 列之后的列全部属于 $R$：
    ```
    R = [-5.0, 0.0
          0.0, -5.0]
    ```

    输出"TAU"为 2 个反射子标量，本例 LAPACK 口径下 $v_1=(1,\ 0.5)$、$\tau_1=1.6$，第二个反射子退化（$\tau_2=0$，列主序下输出 A 的第二列为 $R$ 的第二列）：

    ```
    TAU = [ 1.6,  0.0 ]
    ```

    由因子可显式构造正交矩阵 $Q = H(1)H(2) = I - \tau_1 v_1 v_1^T$（用 [Sorgqr](sorgqr.md) 或手工重建）：

    ```
    Q = [ -0.6, -0.8
          -0.8,  0.6 ]
    ```

    满足 $A=Q\cdot R$ 与 $Q^T Q=I$（numpy 可复核）。\
    符号约定与 LAPACK sgeqrf 一致，因此同一输入重复调用的结果<strong>逐位相同</strong>。

## 函数原型
- 函数定义
    ```
    aclsolverStatus_t aclsolverSgeqrf_bufferSize(
        aclsolverHandle_t handle,
        int m,
        int n,
        float *A,
        int lda,
        int *Lwork);

    aclsolverStatus_t aclsolverSgeqrf(
        aclsolverHandle_t handle,
        int m,
        int n,
        float *A,
        int lda,
        float *TAU,
        float *Workspace,
        int Lwork,
        int *devInfo);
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
        <td align="left">solver handle，通过 aclsolverCreate 创建，且<strong>必须</strong>已通过 aclsolverSetStream 绑定非空 stream（未绑定时返回 ACLSOLVER_STATUS_INVALID_VALUE，不会回落到默认流）；计算在该 stream 上下发</td>
    </tr>
    <tr>
        <td align="center">m</td>
        <td align="center">输入</td>
        <td align="left">矩阵 A 的行数，需满足 m >= 0；两个入口均受 UB 容量约束，当前配置支持 m <= 8192；当 m、n 均非零且 m > 8192 时，`_bufferSize` 与执行接口同口径返回 ACLSOLVER_STATUS_NOT_SUPPORTED（执行接口另写 `devInfo = -1`）；空问题（m 或 n 为 0）不受该上限约束，按下方空问题约定直接返回成功</td>
    </tr>
    <tr>
        <td align="center">n</td>
        <td align="center">输入</td>
        <td align="left">矩阵 A 的列数，需满足 n >= 0</td>
    </tr>
    <tr>
        <td align="center">A</td>
        <td align="center">输入/输出</td>
        <td align="left">输入为矩阵 A，输出上三角为 R、下梯形为 Householder 向量<br>数据类型仅支持 FLOAT32，<strong>列主序</strong>存放，shape 为 [m, n]</td>
    </tr>
    <tr>
        <td align="center">lda</td>
        <td align="center">输入</td>
        <td align="left">A 的 leading dimension，需满足 lda >= max(1, m)；<strong>允许 lda > m</strong>（padding）</td>
    </tr>
    <tr>
        <td align="center">TAU</td>
        <td align="center">输出</td>
        <td align="left">device 侧输出，非空问题必须传入当前 Device 上非空且可写的 FLOAT32 缓冲区，容量至少为 min(m, n) 个元素；空问题可传 nullptr</td>
    </tr>
    <tr>
        <td align="center">Workspace</td>
        <td align="center">输入</td>
        <td align="left">device 侧 workspace，元素数不少于 Lwork</td>
    </tr>
    <tr>
        <td align="center">Lwork</td>
        <td align="center">输入/输出</td>
        <td align="left">_bufferSize 时为输出、主入口时为输入；workspace 的单位是 <strong>float 元素个数</strong>（不是字节），由对应的 _bufferSize 返回</td>
    </tr>
    <tr>
        <td align="center">devInfo</td>
        <td align="center">输出</td>
        <td align="left">device 侧 int32：成功写 0，第 i 个参数非法写 -i（handle 不计入）<br><strong>不可为 nullptr</strong>（为空返回 ACLSOLVER_STATUS_INVALID_VALUE）</td>
    </tr>
    </table>

- 算子约束：
  - **元素量级窗口**：要求 `5e-20 < max|A| < 1.8e19`。面板分解为了性能把反射子的归一化推迟到最后，这让可用范围**两端都有界**：面板内点积在 ~max|A| 量级的向量上做、乘积达 max|A|² （上界由此而来）；而存下来的反射子标量量级是 1/max|A|²（下界由此而来）。窗口外的输出含非有限值、调用方可检测，但不返回错误码。两个边界都是在 <term>Ascend 950PR</term> 上实测的，数量级分别约为 √FLT_MAX 与 1/√FLT_MAX。
  - m、n 均允许为 0（空问题）：此时 _bufferSize 返回 Lwork = 0，主入口写 devInfo = 0 并直接返回成功，不下发 kernel。
  - _bufferSize 不读 A，允许传 nullptr：调用方通常先问尺寸再分配。
  - devInfo 的 -i 语义按 LAPACK 约定，i 为参数序号（不含 handle）。
  - 本实现为融合的单个 MIX kernel（AIV 做面板分解与 T 递推、AIC 做尾随更新），不依赖显式 Q。

- 调用实现
    使用内核调用符<<<>>>调用核函数。

## 返回值

两个入口均返回 `aclsolverStatus_t`：

| 返回值 | 触发条件 |
|---|---|
| `ACLSOLVER_STATUS_SUCCESS` | 查询返回 Lwork 或分解已提交；不代表异步数值一定成功（devInfo 须同步后读取） |
| `ACLSOLVER_STATUS_HANDLE_IS_NULLPTR` | 仅主入口：handle 为 nullptr |
| `ACLSOLVER_STATUS_INVALID_VALUE` | 参数非法（`devInfo` 为 nullptr、`CheckShape` 形状不满足等；主入口另写 `devInfo = -i`，handle 不计入编号）；主入口另含 handle 未绑定 stream |
| `ACLSOLVER_STATUS_NOT_SUPPORTED` | m、n 均非零时 m 超过当前 kernel 支持的行数上限（见 m 参数行，两入口同口径；主入口该分支先写 `devInfo = -1` 再返回）；空问题不触发该返回值 |
| `ACLSOLVER_STATUS_INTERNAL_ERROR` | 仅主入口：取平台信息失败或 AIC 核数为 0 |
| `ACLSOLVER_STATUS_MAPPING_ERROR` | 仅主入口：空问题路径写 `devInfo = 0` 失败 |
| `ACLSOLVER_STATUS_EXECUTION_FAILED` | 仅主入口：kernel 下发后线程级错误（`aclrtPeekAtLastError`，该路径不写 devInfo） |

`_bufferSize` 显式 `(void)handle`（尺寸查询与 handle/stream 无关），handle 为空仍可查询成功；其无 devInfo 参数，参数错误仅以返回码表达。

## 调用示例
- 完整代码示例：[aclsolverSgeqrf示例](../../tests/sgeqrf/sgeqrf_test.cpp)
- 核心调用步骤：

    ```
    #include <algorithm>
    #include "acl/acl.h"
    #include "cann_ops_solver.h"

    #include <cstdio>

    #define LOG_PRINT(message, ...) \
        std::printf(message, ##__VA_ARGS__)

    int32_t main(int32_t argc, char *argv[])
    {
        // 固定写法，acl 初始化
        int32_t deviceId = 0;
        aclrtStream stream = nullptr;
        aclInit(nullptr);
        aclrtSetDevice(deviceId);
        aclrtCreateStream(&stream);

        // 创建 solver handle 并设置 stream
        aclsolverHandle_t handle = nullptr;
        aclsolverCreate(&handle);
        aclsolverSetStream(handle, stream);

        // 构造输入数据（列主序）
        int m = 2;
        int n = 2;
        int lda = m;
        int Lwork = 0;
        aclsolverSgeqrf_bufferSize(handle, m, n, nullptr, lda, &Lwork);

        void *dA = nullptr, *dTau = nullptr, *dWork = nullptr, *dInfo = nullptr;
        aclrtMalloc(&dA, static_cast<size_t>(lda) * n * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
        aclrtMalloc(&dTau, static_cast<size_t>(std::min(m, n)) * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
        aclrtMalloc(&dWork, static_cast<size_t>(Lwork) * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
        aclrtMalloc(&dInfo, sizeof(int32_t), ACL_MEM_MALLOC_HUGE_FIRST);
        const float hostA[] = {3.0f, 4.0f, 4.0f, -3.0f};
        int32_t status = aclrtMemcpy(dA, sizeof(hostA), hostA, sizeof(hostA), ACL_MEMCPY_HOST_TO_DEVICE);
        if (status == ACL_SUCCESS)
        {
            status = aclsolverSgeqrf(handle, m, n, reinterpret_cast<float *>(dA), lda,
                                     reinterpret_cast<float *>(dTau), reinterpret_cast<float *>(dWork), Lwork,
                                     reinterpret_cast<int *>(dInfo));
            if (status == ACLSOLVER_STATUS_SUCCESS)
            {
                status = aclrtSynchronizeStream(stream);
            }
        }
        if (status != ACL_SUCCESS)
        {
            LOG_PRINT("Sgeqrf example failed. ERROR: %d\n", status);
        }

        aclrtFree(dA); aclrtFree(dTau); aclrtFree(dWork); aclrtFree(dInfo);


        // 释放资源
        aclsolverDestroy(handle);
        aclrtDestroyStream(stream);
        aclrtResetDevice(deviceId);
        aclFinalize();

        return status;
    }
    ```
