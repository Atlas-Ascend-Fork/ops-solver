# Sorgqr

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Atlas 200I/500 A2 推理产品</term>    |     ×    |
|  <term>Atlas 推理系列产品</term>    |     ×    |
|  <term>Atlas 训练系列产品</term>    |     ×    |
|  <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>   |     ×    |
|  <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>     |     ×    |
|  <term>Ascend 950PR/Ascend 950DT</term>   |     √    |


注：本算子的 kernel 位于`src/sorgqr/arch35/`，仅在 SOC 为 ascend950 时参与编译（见`src/CMakeLists.txt`
的架构目录机制），其他产品不提供该接口的实现。实现与验证在<term>Ascend 950PR</term>上完成，
同架构的<term>Ascend 950DT</term>复用同一份 arch35 代码。

## 上下游接口

输入反射器来自 [Sgeqrf 分解](sgeqrf.md)；应用 Q 到矩阵见 [Sormqr](sormqr.md)；最小二乘直接求解见 [Sgels](sgels.md)。

## 功能说明

- 接口功能\
    aclsolverSorgqr：把 Sgeqrf 产生的 Householder 表示展开成显式的正交矩阵 Q 的前 n 列。

- 计算公式
    $$
    Q = H(1) H(2) \cdots H(k), \quad H(i) = I - \tau_i v_i v_i^T
    $$
    输出为 $Q$ 的前 $n$ 列（$m \times n$），就地覆盖 A。

- 示例 \
    输入"A"与"tau"为 [Sgeqrf 示例](sgeqrf.md)对矩阵 $A=\begin{bmatrix} 3 & 4 \\ 4 & -3 \end{bmatrix}$ 的输出（列主序紧凑存储与 TAU=[1.6, 0.0]），\
    输入"m"为：2、输入"n"为：2、输入"k"为：2，\
    调用"aclsolverSorgqr"算子后，"A"被覆盖为 $Q$ 的前 $n$ 列，满足 $Q^T Q = I$：

    ```
    Q = [ -0.6, -0.8
          -0.8,  0.6 ]
    ```

    与 [Sgeqrf 示例](sgeqrf.md)给出的 Q 逐元素一致（numpy 可复核 $A = QR$）。\
    $k = 0$ 时结果是单位阵的前 $n$ 列，并<strong>显式写出</strong>（与 LAPACK sorgqr 一致）。

## 函数原型
- 函数定义
    ```
    aclsolverStatus_t aclsolverSorgqr_bufferSize(
        aclsolverHandle_t handle,
        int m,
        int n,
        int k,
        const float *A,
        int lda,
        const float *tau,
        int *lwork);

    aclsolverStatus_t aclsolverSorgqr(
        aclsolverHandle_t handle,
        int m,
        int n,
        int k,
        float *A,
        int lda,
        const float *tau,
        float *work,
        int lwork,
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
        <td align="left">Q 的行数，需满足 m >= 0；非空问题（n > 0）时 m <= 4096（超限返回 ACLSOLVER_STATUS_NOT_SUPPORTED）；空问题（n = 0）不受该上限约束，按下方算子约束的空问题约定直接返回成功</td>
    </tr>
    <tr>
        <td align="center">n</td>
        <td align="center">输入</td>
        <td align="left">Q 的列数，需满足 0 <= n <= m</td>
    </tr>
    <tr>
        <td align="center">k</td>
        <td align="center">输入</td>
        <td align="left">反射子个数，需满足 0 <= k <= n</td>
    </tr>
    <tr>
        <td align="center">A</td>
        <td align="center">输入/输出</td>
        <td align="left">输入为 Sgeqrf 的 Householder 表示，输出被覆盖为 Q 的前 n 列<br>数据类型仅支持 FLOAT32，<strong>列主序</strong>存放</td>
    </tr>
    <tr>
        <td align="center">lda</td>
        <td align="center">输入</td>
        <td align="left">A 的 leading dimension，需满足 lda >= max(1, m)；允许 lda > m</td>
    </tr>
    <tr>
        <td align="center">tau</td>
        <td align="center">输入</td>
        <td align="left">Sgeqrf 输出的 k 个反射子标量<br>数据类型仅支持 FLOAT32</td>
    </tr>
    <tr>
        <td align="center">work</td>
        <td align="center">输入</td>
        <td align="left">device 侧 workspace，元素数不少于 lwork</td>
    </tr>
    <tr>
        <td align="center">lwork</td>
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
  - 输入必须是 Sgeqrf 的输出（Householder 表示），<strong>不是</strong>未分解的矩阵。
  - 仅 n = 0（包括 m = n = 0）属于空问题，此时 lwork = 0，主入口写 devInfo = 0 直接返回成功；m = 0 且 n > 0 不满足 n <= m，返回参数错误。
  - _bufferSize 不读 A 与 tau，允许传 nullptr。
  - 内部对"输出 tile 数少于 AIC 核数"的窄 GEMM 采用确定性分 K（各份写独立 partial、AIV 按固定次序归约，不使用原子加），因此同输入多次运行结果逐位一致。

- 调用实现
    使用内核调用符<<<>>>调用核函数。

## 返回值

两个入口均返回 `aclsolverStatus_t`：

| 返回值 | 触发条件 |
|---|---|
| `ACLSOLVER_STATUS_SUCCESS` | 查询返回 Lwork 或 Q 生成已提交；不代表异步数值一定成功（devInfo 须同步后读取） |
| `ACLSOLVER_STATUS_HANDLE_IS_NULLPTR` | 仅主入口：handle 为 nullptr |
| `ACLSOLVER_STATUS_INVALID_VALUE` | 参数非法（`lwork` 为 nullptr、`CheckShape` 形状不满足、lwork 小于查询值等；主入口另写 `devInfo = -i`，handle 不计入编号）；主入口另含 handle 未绑定 stream |
| `ACLSOLVER_STATUS_NOT_SUPPORTED` | 非空问题（n > 0）时 m 超过当前 kernel 上限 ORGQR_MAX_ROWS（见 m 参数行，两入口同口径）；空问题不触发该返回值 |
| `ACLSOLVER_STATUS_INTERNAL_ERROR` | 仅主入口：平台资源查询失败（核数为 0 等） |
| `ACLSOLVER_STATUS_EXECUTION_FAILED` | 仅主入口：kernel 下发后线程级错误 |
| `ACLSOLVER_STATUS_MAPPING_ERROR` | 仅主入口：WriteInfo 写 device info 失败 |

`_bufferSize` 显式 `(void)handle`（尺寸查询与 handle/stream 无关，sorgqr_host.cpp:146），handle 为空仍可查询成功；其无 devInfo 参数，参数错误仅以返回码表达。

## 调用示例
- 完整代码示例：[aclsolverSorgqr示例](../../tests/sorgqr/sorgqr_test.cpp)
- 核心调用步骤：

    ```
    #include <vector>
    #include "acl/acl.h"
    #include "cann_ops_solver.h"

    #include <cstdio>

    #define CHECK_RET(cond, return_expr) \
        do {                            \
            if (!(cond)) {              \
                return_expr;            \
            }                           \
        } while (0)

    #define LOG_PRINT(message, ...) \
        std::printf(message, ##__VA_ARGS__)

    int32_t main(int32_t argc, char *argv[])
    {
        // 固定写法，acl 初始化与资源申请；任一步失败统一走 cleanup，按已完成步骤集中释放
        int32_t deviceId = 0;
        aclrtStream stream = nullptr;
        aclsolverHandle_t handle = nullptr;
        void *dA = nullptr, *dTau = nullptr, *dGeqrfWork = nullptr, *dWork = nullptr, *dInfo = nullptr;
        int32_t factorInfo = 0;
        int32_t qInfo = 0;
        int32_t status = ACL_SUCCESS;
        int m = 4, n = 4, k = 4;
        int lda = m;
        float hostA[16] = {4.0f, 1.0f, 0.0f, 0.0f,
                           1.0f, 4.0f, 1.0f, 0.0f,
                           0.0f, 1.0f, 4.0f, 1.0f,
                           0.0f, 0.0f, 1.0f, 4.0f};
        int lwork = 0;
        int geqrfLwork = 0;

        status = aclInit(nullptr);
        if (status != ACL_SUCCESS)
        {
            return status;
        }
        status = aclrtSetDevice(deviceId);
        if (status != ACL_SUCCESS)
        {
            goto cleanup;
        }
        status = aclrtCreateStream(&stream);
        if (status != ACL_SUCCESS)
        {
            goto cleanup;
        }

        // 创建 solver handle 并设置 stream
        status = aclsolverCreate(&handle);
        if (status != ACL_SUCCESS)
        {
            goto cleanup;
        }
        status = aclsolverSetStream(handle, stream);
        if (status != ACL_SUCCESS)
        {
            goto cleanup;
        }

        // 构造已初始化的列主序矩阵，并先用 aclsolverSgeqrf 生成合法的 Householder 表示与 tau
        status = aclsolverSorgqr_bufferSize(handle, m, n, k, nullptr, lda, nullptr, &lwork);
        if (status != ACLSOLVER_STATUS_SUCCESS)
        {
            LOG_PRINT("aclsolverSorgqr_bufferSize failed. ERROR: %d\n", status);
            goto cleanup;
        }

        status = aclsolverSgeqrf_bufferSize(handle, m, n, nullptr, lda, &geqrfLwork);
        if (status != ACLSOLVER_STATUS_SUCCESS)
        {
            LOG_PRINT("aclsolverSgeqrf_bufferSize failed. ERROR: %d\n", status);
            goto cleanup;
        }

        status = aclrtMalloc(&dA, static_cast<size_t>(lda) * n * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
        if (status != ACL_SUCCESS)
        {
            LOG_PRINT("aclrtMalloc dA failed. ERROR: %d\n", status);
            goto cleanup;
        }
        status = aclrtMalloc(&dTau, static_cast<size_t>(k) * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
        if (status != ACL_SUCCESS)
        {
            LOG_PRINT("aclrtMalloc dTau failed. ERROR: %d\n", status);
            goto cleanup;
        }
        status = aclrtMalloc(&dGeqrfWork, static_cast<size_t>(geqrfLwork) * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
        if (status != ACL_SUCCESS)
        {
            LOG_PRINT("aclrtMalloc dGeqrfWork failed. ERROR: %d\n", status);
            goto cleanup;
        }
        status = aclrtMalloc(&dWork, static_cast<size_t>(lwork) * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
        if (status != ACL_SUCCESS)
        {
            LOG_PRINT("aclrtMalloc dWork failed. ERROR: %d\n", status);
            goto cleanup;
        }
        status = aclrtMalloc(&dInfo, sizeof(int32_t), ACL_MEM_MALLOC_HUGE_FIRST);
        if (status != ACL_SUCCESS)
        {
            LOG_PRINT("aclrtMalloc dInfo failed. ERROR: %d\n", status);
            goto cleanup;
        }

        status = aclrtMemcpy(dA, static_cast<size_t>(lda) * n * sizeof(float), hostA,
                             static_cast<size_t>(lda) * n * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE);
        if (status != ACL_SUCCESS)
        {
            LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", status);
            goto cleanup;
        }

        // 先分解出 Householder 表示（aclsolverSgeqrf 的输出即 aclsolverSorgqr 的输入）
        status = aclsolverSgeqrf(handle, m, n, reinterpret_cast<float *>(dA), lda,
                                 reinterpret_cast<float *>(dTau), reinterpret_cast<float *>(dGeqrfWork),
                                 geqrfLwork, reinterpret_cast<int *>(dInfo));
        if (status != ACLSOLVER_STATUS_SUCCESS)
        {
            LOG_PRINT("aclsolverSgeqrf failed. ERROR: %d\n", status);
            goto cleanup;
        }
        status = aclrtSynchronizeStream(stream);
        if (status != ACL_SUCCESS)
        {
            LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", status);
            goto cleanup;
        }
        status = aclrtMemcpy(&factorInfo, sizeof(factorInfo), dInfo, sizeof(factorInfo), ACL_MEMCPY_DEVICE_TO_HOST);
        if (status != ACL_SUCCESS)
        {
            LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", status);
            goto cleanup;
        }
        if (factorInfo != 0)
        {
            LOG_PRINT("aclsolverSgeqrf factorization failed. info: %d\n", factorInfo);
            status = factorInfo;
            goto cleanup;
        }

        // 调用 aclsolverSorgqr
        status = aclsolverSorgqr(handle, m, n, k, reinterpret_cast<float *>(dA), lda,
                                 reinterpret_cast<const float *>(dTau), reinterpret_cast<float *>(dWork), lwork,
                                 reinterpret_cast<int *>(dInfo));
        if (status != ACLSOLVER_STATUS_SUCCESS)
        {
            LOG_PRINT("aclsolverSorgqr failed. ERROR: %d\n", status);
            goto cleanup;
        }
        status = aclrtSynchronizeStream(stream);
        if (status != ACL_SUCCESS)
        {
            LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", status);
            goto cleanup;
        }
        status = aclrtMemcpy(&qInfo, sizeof(qInfo), dInfo, sizeof(qInfo), ACL_MEMCPY_DEVICE_TO_HOST);
        if (status != ACL_SUCCESS)
        {
            LOG_PRINT("Copy Q info failed. ERROR: %d\n", status);
            goto cleanup;
        }
        if (qInfo != 0)
        {
            LOG_PRINT("aclsolverSorgqr failed. info: %d\n", qInfo);
            status = qInfo;
        }

    cleanup:
        // 集中释放：先释放设备缓冲与 handle，再销毁 stream（与 cpotrf.md 示例一致）
        if (dA != nullptr)
        {
            (void)aclrtFree(dA);
        }
        if (dTau != nullptr)
        {
            (void)aclrtFree(dTau);
        }
        if (dGeqrfWork != nullptr)
        {
            (void)aclrtFree(dGeqrfWork);
        }
        if (dWork != nullptr)
        {
            (void)aclrtFree(dWork);
        }
        if (dInfo != nullptr)
        {
            (void)aclrtFree(dInfo);
        }
        if (handle != nullptr)
        {
            (void)aclsolverDestroy(handle);
        }
        if (stream != nullptr)
        {
            (void)aclrtDestroyStream(stream);
        }
        (void)aclrtResetDevice(deviceId);
        (void)aclFinalize();
        return status;
    }
    ```
