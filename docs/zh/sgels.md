# SSgels

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Atlas 200I/500 A2 推理产品</term>    |     ×    |
|  <term>Atlas 推理系列产品</term>    |     ×    |
|  <term>Atlas 训练系列产品</term>    |     ×    |
|  <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>   |     ×    |
|  <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>     |     ×    |
|  <term>Ascend 950PR/Ascend 950DT</term>   |     √    |


注：本算子的 kernel 位于`src/sgels/arch35/`，仅在 SOC 为 ascend950 时参与编译（见`src/CMakeLists.txt`
的架构目录机制），其他产品不提供该接口的实现。实现与验证在<term>Ascend 950PR</term>上完成，
同架构的<term>Ascend 950DT</term>复用同一份 arch35 代码。

## 上下游接口

内部经 [Sgeqrf 分解](sgeqrf.md)+[Sormqr 应用 Q](sormqr.md)+回代实现；复数版见 [CCgels](ccgels.md)。

## 功能说明

- 接口功能\
    aclsolverSSgels：求解超定线性最小二乘问题。

- 计算公式
    $$
    \min_X \lVert A X - B \rVert_F, \qquad A \in \mathbb{R}^{m \times n},\ m \ge n
    $$
    对满列秩矩阵，先计算 $A = Q R$，取 $R$ 的前 $n$ 行得到 $n \times n$ 上三角矩阵 $R_1$，再通过回代求解 $R_1 X = (Q^T B)(1{:}n, :)$。

- 示例 \
    输入"dA"为与 [Sgetrf 示例](sgetrf.md)同一矩阵的 4 阶系数矩阵 $A_0$，"dB"为右端项：
    ```
    A0 = [ 4.0, 3.0, 2.0, 1.0
           3.0, 4.0, 3.0, 2.0
           2.0, 3.0, 4.0, 3.0
           1.0, 2.0, 3.0, 4.0 ]
    ```
    ```
    dB = [ 10.0
            8.0
            8.0
           10.0 ]
    ```

    输入"m"为：4、输入"n"为：4、输入"nrhs"为：1，\
    调用"aclsolverSSgels"算子后，\
    输出"dX"为 $n \times nrhs$ 的最小二乘解（$A_0$ 方阵可逆时与线性系统 $A_0 X=B$ 的解一致）：

    ```
    [  3.0
      -1.0
      -1.0
       3.0 ]
    ```

    "dA" 的内容被分解结果覆盖，"dB" <strong>不被修改</strong>，"niter" 恒为 0（直接求解路径）。
    数值满足 $\min_X \lVert A_0 X - dB \rVert_2$（numpy 可复核）。

## 函数原型
- 函数定义
    ```
    aclsolverStatus_t aclsolverSSgels_bufferSize(
        aclsolverHandle_t handle,
        int m,
        int n,
        int nrhs,
        float *dA,
        int ldda,
        float *dB,
        int lddb,
        float *dX,
        int lddx,
        void *dwork,
        size_t *lwork_bytes);

    aclsolverStatus_t aclsolverSSgels(
        aclsolverHandle_t handle,
        int m,
        int n,
        int nrhs,
        float *dA,
        int ldda,
        float *dB,
        int lddb,
        float *dX,
        int lddx,
        void *dWorkspace,
        size_t lwork_bytes,
        int *niter,
        int *dinfo);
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
        <td align="left">A 的行数，需满足 m >= n >= 0；非空问题还需满足 m <= 4096，超限时两个入口均返回 ACLSOLVER_STATUS_INVALID_VALUE</td>
    </tr>
    <tr>
        <td align="center">n</td>
        <td align="center">输入</td>
        <td align="left">A 的列数，需满足 n >= 0；非空问题还需满足 n <= 4096，超限时两个入口均返回 ACLSOLVER_STATUS_INVALID_VALUE</td>
    </tr>
    <tr>
        <td align="center">nrhs</td>
        <td align="center">输入</td>
        <td align="left">右端项个数，需满足 nrhs >= 0；当 m、n、nrhs 均非零时还需满足 nrhs <= 128，超限时两个入口均返回 ACLSOLVER_STATUS_INVALID_VALUE（主入口写 dinfo = -3）</td>
    </tr>
    <tr>
        <td align="center">dA</td>
        <td align="center">输入/输出</td>
        <td align="left">系数矩阵，<strong>内容会被分解结果破坏</strong><br>数据类型仅支持 FLOAT32，<strong>列主序</strong>，shape 为 [m, n]</td>
    </tr>
    <tr>
        <td align="center">ldda</td>
        <td align="center">输入</td>
        <td align="left">dA 的 leading dimension，需满足 ldda >= max(1, m)</td>
    </tr>
    <tr>
        <td align="center">dB</td>
        <td align="center">输入</td>
        <td align="left">右端项矩阵，<strong>只读、不被修改</strong><br>数据类型仅支持 FLOAT32，<strong>列主序</strong>，shape 为 [m, nrhs]</td>
    </tr>
    <tr>
        <td align="center">lddb</td>
        <td align="center">输入</td>
        <td align="left">dB 的 leading dimension，需满足 lddb >= max(1, m)</td>
    </tr>
    <tr>
        <td align="center">dX</td>
        <td align="center">输出</td>
        <td align="left">最小二乘解，shape 为 [n, nrhs]，<strong>列主序</strong><br>非空问题中不得与 dB 或 dA 的存储区间重叠（返回 ACLSOLVER_STATUS_INVALID_VALUE；dinfo = -8）</td>
    </tr>
    <tr>
        <td align="center">lddx</td>
        <td align="center">输入</td>
        <td align="left">dX 的 leading dimension，需满足 lddx >= max(1, n)</td>
    </tr>
    <tr>
        <td align="center">dwork</td>
        <td align="center">—</td>
        <td align="left">仅存在于 _bufferSize 签名，为接口形状兼容保留，不读取或写入，可传 nullptr</td>
    </tr>
    <tr>
        <td align="center">dWorkspace</td>
        <td align="center">输入</td>
        <td align="left">device 侧 workspace，字节数不少于 lwork_bytes</td>
    </tr>
    <tr>
        <td align="center">lwork_bytes</td>
        <td align="center">输入/输出</td>
        <td align="left">_bufferSize 时为输出、主入口时为输入；单位是<strong>字节</strong></td>
    </tr>
    <tr>
        <td align="center">niter</td>
        <td align="center">输出</td>
        <td align="left">host 侧 int32：精化迭代次数。本实现为直接 QR 解、<strong>恒为 0</strong>；<strong>不可为 nullptr</strong>（为空写 dinfo = -12 并返回 ACLSOLVER_STATUS_INVALID_VALUE）</td>
    </tr>
    <tr>
        <td align="center">dinfo</td>
        <td align="center">输出</td>
        <td align="left">device 侧 int32：成功写 0，第 i 个参数非法写 -i（handle 不计入）<br><strong>不可为 nullptr</strong>（为空时返回 ACLSOLVER_STATUS_INVALID_VALUE，不写任何输出）</td>
    </tr>
    </table>

- 算子约束：
  - **元素量级窗口**：内部 QR 与 aclsolverSgeqrf 同一约束，要求 `5e-20 < max|dA| < 1.8e19`。
  - **满列秩假设**：A 须满列秩（`rank(A)=n`）。实现不做秩亏检测；若 QR 得到的 R 存在精确零对角元，回代会按 IEEE 语义使受影响的 dX 列出现 Inf/NaN，dinfo 不报告秩亏。调用方需要自行检查 dX 的有限性。
  - 仅支持超定/方阵情形 <strong>m >= n</strong>；m < n 返回参数错误。
  - m、n、nrhs 任一为 0 时 lwork_bytes = 0，主入口在完成 handle、已绑定流及 dinfo/niter 基本指针检查后写 dinfo = 0 并返回成功。
  - 两个入口仅在 m、n、nrhs 均非零时检查 m 和 n 的上限 4096 以及 nrhs 的上限 128。
  - 非空问题中，<strong>dX 与 dB、dA 的存储区间均不得重叠</strong>（按 ld×列数计算，返回 ACLSOLVER_STATUS_INVALID_VALUE，dinfo = -8）；dB 是只读输入，内部先整块拷入 workspace；dX 与 dA 重叠会覆盖 QR 因子。
  - 内部按 aclsolverSgeqrf -> aclsolverSormqr(LEFT, OP_T) -> 上三角回代三步实现，前两步直接调用本仓公开接口。
  - 本接口内部在同一条流上依次执行 QR 分解、正交变换和回代，并复用 workspace 中的阶段临时区域。调用方须保证 workspace 在流中任务完成前有效，并避免其他未同步的流同时访问该区域。

- 调用实现
    使用内核调用符<<<>>>调用核函数。

## 返回值

两个入口均返回 `aclsolverStatus_t`：

| 返回值 | 触发条件 |
|---|---|
| `ACLSOLVER_STATUS_SUCCESS` | 查询返回 lwork_bytes 或求解已提交；不代表异步数值一定成功（dinfo 须同步后读取） |
| `ACLSOLVER_STATUS_HANDLE_IS_NULLPTR` | handle 为 nullptr（两入口均检查，sgels_host.cpp:163/:294） |
| `ACLSOLVER_STATUS_INVALID_VALUE` | 参数非法（`dinfo`/`lwork_bytes` 为 nullptr、`CheckShape` 形状不满足、dX 与 dA/dB 重叠、workspace 不足等；主入口另写 `dinfo = -i`，handle 不计入编号）；主入口另含 handle 未绑定 stream |
| `ACLSOLVER_STATUS_INTERNAL_ERROR` | 仅主入口：平台资源查询失败（AIC 核数为 0 等） |
| `ACLSOLVER_STATUS_EXECUTION_FAILED` | 仅主入口：kernel 下发后线程级错误 |
| `ACLSOLVER_STATUS_MAPPING_ERROR` | 仅主入口：`aclrtMemcpyAsync` 将 `B` 拷贝到工作区的 Device 间拷贝任务下发失败，或空问题时 `aclrtMemcpy` 向 `dinfo` 写零失败 |

与同族 sgeqrf/sorgqr/sormqr 不同：`_bufferSize` 也检查 handle 非空（sgels_host.cpp:163，其内部 PlanWorkspace 透传子查询）；其无 dinfo 参数，参数错误仅以返回码表达。

## 调用示例
- 完整代码示例：[aclsolverSSgels示例](../../tests/sgels/sgels_test.cpp)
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
        int m = 8, n = 4, nrhs = 1;
        int ldda = m, lddb = m, lddx = n;
        std::vector<float> hA(static_cast<size_t>(ldda) * n, 0.0f);
        std::vector<float> hB(static_cast<size_t>(lddb) * nrhs, 1.0f);
        for (int i = 0; i < n; ++i) {
            hA[static_cast<size_t>(i) * ldda + i] = 1.0f;
        }
        size_t lworkBytes = 0;
        aclsolverSSgels_bufferSize(handle, m, n, nrhs, nullptr, ldda, nullptr, lddb, nullptr, lddx, nullptr,
                                   &lworkBytes);

        void *dA = nullptr, *dB = nullptr, *dX = nullptr, *dWork = nullptr, *dInfo = nullptr;
        aclrtMalloc(&dA, static_cast<size_t>(ldda) * n * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
        aclrtMalloc(&dB, static_cast<size_t>(lddb) * nrhs * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
        aclrtMalloc(&dX, static_cast<size_t>(lddx) * nrhs * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
        aclrtMalloc(&dWork, lworkBytes, ACL_MEM_MALLOC_HUGE_FIRST);
        aclrtMalloc(&dInfo, sizeof(int32_t), ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(aclrtMemcpy(dA, hA.size() * sizeof(float), hA.data(), hA.size() * sizeof(float),
                              ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS,
                  LOG_PRINT("Copy dA failed.\n"); return -1);
        CHECK_RET(aclrtMemcpy(dB, hB.size() * sizeof(float), hB.data(), hB.size() * sizeof(float),
                              ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS,
                  LOG_PRINT("Copy dB failed.\n"); return -1);

        // 调用 aclsolverSSgels
        int niter = 0;
        auto ret = aclsolverSSgels(handle, m, n, nrhs, reinterpret_cast<float *>(dA), ldda,
                                   reinterpret_cast<float *>(dB), lddb, reinterpret_cast<float *>(dX), lddx,
                                   dWork, lworkBytes, &niter, reinterpret_cast<int *>(dInfo));
        CHECK_RET(ret == ACLSOLVER_STATUS_SUCCESS, LOG_PRINT("aclsolverSSgels failed. ERROR: %d\n", ret); return ret);
        CHECK_RET(aclrtSynchronizeStream(stream) == ACL_SUCCESS,
                  LOG_PRINT("Stream synchronization failed.\n"); return -1);
        int32_t info = -1;
        CHECK_RET(aclrtMemcpy(&info, sizeof(info), dInfo, sizeof(info), ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS,
                  LOG_PRINT("Copy dinfo failed.\n"); return -1);
        CHECK_RET(info == 0, LOG_PRINT("aclsolverSSgels dinfo=%d\n", info); return -1);

        aclrtFree(dA); aclrtFree(dB); aclrtFree(dX); aclrtFree(dWork); aclrtFree(dInfo);


        // 释放资源
        aclsolverDestroy(handle);
        aclrtDestroyStream(stream);
        aclrtResetDevice(deviceId);
        aclFinalize();

        return 0;
    }
    ```
