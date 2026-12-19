# Sormqr

## Product Support

|Product             |  Supported  |
|:-------------------------|:----------:|
|  <term>Atlas 200I/500 A2 inference products</term>    |     ×    |
|  <term>Atlas inference products</term>    |     ×    |
|  <term>Atlas training products</term>    |     ×    |
|  <term>Atlas A3 training products/Atlas A3 inference products</term>   |     ×    |
|  <term>Atlas A2 training products/Atlas A2 inference products</term>     |     ×    |
|  <term>Ascend 950PR/Ascend 950DT</term>   |     √    |


Note: the kernel of this operator is located in `src/sormqr/arch35/`, and participates in compilation only when the SOC is ascend950 (see the architecture directory mechanism in `src/CMakeLists.txt`); other products do not provide the implementation of this API. The implementation and verification are completed on <term>Ascend 950PR</term>,
and <term>Ascend 950DT</term> of the same architecture reuses the same arch35 code.

## Upstream and Downstream APIs

The input reflectors come from the [Sgeqrf factorization](sgeqrf.md); for constructing the explicit Q, see [Sorgqr](sorgqr.md); for direct least squares solving, see [Sgels](sgels.md).

## Function Description

- API function\
    aclsolverSormqr: computes $op(Q) \cdot C$ (side = LEFT) or $C \cdot op(Q)$ (side = RIGHT), overwriting C in place.

- Computation formula
    $$
    C \leftarrow op(Q) \cdot C \;(\text{LEFT}), \qquad C \leftarrow C \cdot op(Q) \;(\text{RIGHT})
    $$
    where $Q = H(1) H(2) \cdots H(k)$ is given by the output of Sgeqrf; $op(Q) = Q$ (trans = N) or $Q^T$ (trans = T / C, which are equivalent for real numbers).

- Example \
    The inputs "A" and "tau" are the outputs of the [Sgeqrf example](sgeqrf.md) for the matrix $A=\begin{bmatrix} 3 & 4 \\ 4 & -3 \end{bmatrix}$ (compact storage and TAU=[1.6, 0.0], the same as the [Sorgqr example](sorgqr.md)), \
    the input "C" is the original matrix A, with side = ACLSOLVER_SIDE_LEFT and trans = ACLSOLVER_OP_T ($m=2$, $n=2$, $k=2$), \
    After invoking the "aclsolverSormqr" operator, "C" is overwritten with $Q^T C = Q^T A = R$:

    ```
    [ -5.0,  0.0
       0.0, -5.0 ]
    ```

    The values are element-by-element consistent with the R output of the [Sgeqrf example](sgeqrf.md) (verifiable with numpy for $Q^T A$). \
    When $k = 0$, $op(Q) = I$, and C remains unchanged.

## Function Prototype
- Function definition
    ```
    aclsolverStatus_t aclsolverSormqr_bufferSize(
        aclsolverHandle_t handle,
        aclsolverSideMode_t side,
        aclsolverOperation_t trans,
        int m,
        int n,
        int k,
        const float *A,
        int lda,
        const float *tau,
        const float *C,
        int ldc,
        int *lwork);

    aclsolverStatus_t aclsolverSormqr(
        aclsolverHandle_t handle,
        aclsolverSideMode_t side,
        aclsolverOperation_t trans,
        int m,
        int n,
        int k,
        const float *A,
        int lda,
        const float *tau,
        float *C,
        int ldc,
        float *work,
        int lwork,
        int *devInfo);
    ```
- Parameter description:
    <table>
    <tr>
        <td align="center">Parameter Name</td>
        <td align="center">Input/Output</td>
        <td align="center">Description</td>
    </tr>
    <tr>
        <td align="center">handle</td>
        <td align="center">Input</td>
        <td align="left">Solver handle, created through aclsolverCreate, and <strong>must</strong> have bound a non-null stream through aclsolverSetStream (if not bound, ACLSOLVER_STATUS_INVALID_VALUE is returned, and it does not fall back to the default stream); computation is dispatched on this stream</td>
    </tr>
    <tr>
        <td align="center">side</td>
        <td align="center">Input</td>
        <td align="left">ACLSOLVER_SIDE_LEFT applies from the left, and ACLSOLVER_SIDE_RIGHT applies from the right; other values return a parameter error</td>
    </tr>
    <tr>
        <td align="center">trans</td>
        <td align="center">Input</td>
        <td align="left">ACLSOLVER_OP_N applies Q; both ACLSOLVER_OP_T and ACLSOLVER_OP_C apply the transpose of Q (equivalent for real numbers, with bitwise identical results)</td>
    </tr>
    <tr>
        <td align="center">m</td>
        <td align="center">Input</td>
        <td align="left">Number of rows of C, which must satisfy m >= 0</td>
    </tr>
    <tr>
        <td align="center">n</td>
        <td align="center">Input</td>
        <td align="left">Number of columns of C, which must satisfy n >= 0</td>
    </tr>
    <tr>
        <td align="center">k</td>
        <td align="center">Input</td>
        <td align="left">Number of reflectors, which must satisfy 0 <= k <= nq, where nq = m (LEFT) or n (RIGHT). Both entries require nq <= 4096; when m, n, and k are all non-zero and nq exceeds the current kernel upper limit 4096, both _bufferSize and the execution API return ACLSOLVER_STATUS_NOT_SUPPORTED (the main entry additionally writes devInfo = -3/-4). Only in the degenerate cases where m, n, or k is 0 does _bufferSize return lwork = 0 before the nq check, and the execution API returns successfully directly.</td>
    </tr>
    <tr>
        <td align="center">A</td>
        <td align="center">Input</td>
        <td align="left">The Householder representation output by Sgeqrf, with the logical shape [nq, k], where nq = m (LEFT) or n (RIGHT)<br>Only the FLOAT32 data type is supported, stored in <strong>column-major order</strong>, with the column stride specified by lda</td>
    </tr>
    <tr>
        <td align="center">lda</td>
        <td align="center">Input</td>
        <td align="left">The leading dimension of A, which must satisfy lda >= max(1, nq)</td>
    </tr>
    <tr>
        <td align="center">tau</td>
        <td align="center">Input</td>
        <td align="left">The k reflector scalars output by Sgeqrf</td>
    </tr>
    <tr>
        <td align="center">C</td>
        <td align="center">Input/Output</td>
        <td align="left">The matrix transformed by op(Q), overwritten in place<br>Only the FLOAT32 data type is supported, stored in <strong>column-major order</strong>, and the shape is [m, n]</td>
    </tr>
    <tr>
        <td align="center">ldc</td>
        <td align="center">Input</td>
        <td align="left">The leading dimension of C, which must satisfy ldc >= max(1, m)</td>
    </tr>
    <tr>
        <td align="center">work</td>
        <td align="center">Input</td>
        <td align="left">Device-side workspace, with no fewer than lwork elements</td>
    </tr>
    <tr>
        <td align="center">lwork</td>
        <td align="center">Input/Output</td>
        <td align="left">An output for _bufferSize and an input for the main entry; the unit of the workspace is the <strong>number of float elements</strong> (not bytes), returned by the corresponding _bufferSize</td>
    </tr>
    <tr>
        <td align="center">devInfo</td>
        <td align="center">Output</td>
        <td align="left">Device-side int32 output pointer (<strong>must be non-null, and nullptr is not allowed</strong>): 0 is written on success, and -i is written when the i-th parameter is invalid (handle is not counted); if null, ACLSOLVER_STATUS_INVALID_VALUE is returned</td>
    </tr>
    </table>

- Operator constraints:
  - When any of m, n, or k is 0, lwork = 0. In particular, k = 0 means op(Q) = I, and the main entry writes devInfo = 0 and returns successfully directly without dispatching the kernel, with C keeping its original value.
  - _bufferSize does not read A, tau, or C, and passing nullptr is allowed.
  - trans = ACLSOLVER_OP_C and ACLSOLVER_OP_T go through the same computation path for real numbers, with bitwise identical results (the tests include bitwise comparison cases for this).
  - The same as Sorgqr, narrow GEMM uses deterministic K partitioning, ensuring bitwise consistency across repeated runs.

- Invocation implementation
    Invokes the kernel function using the kernel invocation syntax <<<>>>.

## Return Values

Both entries return `aclsolverStatus_t`:

| Return Value | Trigger Condition |
|---|---|
| `ACLSOLVER_STATUS_SUCCESS` | The query returns lwork or the transformation has been submitted; it does not mean the asynchronous numerical computation necessarily succeeds (devInfo must be read after synchronization) |
| `ACLSOLVER_STATUS_HANDLE_IS_NULLPTR` | Main entry only: the handle is nullptr |
| `ACLSOLVER_STATUS_INVALID_VALUE` | Invalid parameters (nullptr `lwork`, `CheckShape` shape not satisfied, lwork less than the queried value, and so on; the main entry additionally writes `devInfo = -i`, and handle is not counted in the numbering); the main entry additionally includes a handle not bound to a stream |
| `ACLSOLVER_STATUS_INTERNAL_ERROR` | Main entry only: platform resource query fails (core count is 0, and so on) |
| `ACLSOLVER_STATUS_EXECUTION_FAILED` | Main entry only: thread-level error after kernel dispatch |
| `ACLSOLVER_STATUS_NOT_SUPPORTED` | Same convention for both entries: when m, n, and k are all non-zero and `nq > 4096`, with an early exit before size derivation (degenerate cases return successfully per the k parameter row note) |
| `ACLSOLVER_STATUS_MAPPING_ERROR` | Main entry only: WriteInfo fails to write the device info |

`_bufferSize` explicitly casts `(void)handle` (the size query is unrelated to handle/stream, sormqr_host.cpp:153), and the query can still succeed when the handle is null; it has no devInfo parameter, and parameter errors are expressed only by the return code.

## Invocation Example
- Complete code example: [aclsolverSormqr example](../../tests/sormqr/sormqr_test.cpp)
- Core invocation steps:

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

    int32_t main()
    {
        // Fixed usage. ACL initialization
        int32_t deviceId = 0;
        aclrtStream stream = nullptr;
        aclInit(nullptr);
        aclrtSetDevice(deviceId);
        aclrtCreateStream(&stream);

        // Create the solver handle and set the stream
        aclsolverHandle_t handle = nullptr;
        aclsolverCreate(&handle);
        aclsolverSetStream(handle, stream);

        // A and tau come from a previous aclsolverSgeqrf invocation; zero reflectors are used as placeholders here and explicitly uploaded.
        int m = 4, n = 2, k = 4;
        int lda = m, ldc = m;
        aclsolverSideMode_t side = ACLSOLVER_SIDE_LEFT;
        aclsolverOperation_t trans = ACLSOLVER_OP_T;
        std::vector<float> hA(static_cast<size_t>(lda) * k, 0.0f);
        std::vector<float> hTau(static_cast<size_t>(k), 0.0f);
        std::vector<float> hC(static_cast<size_t>(ldc) * n, 1.0f);
        int lwork = 0;
        CHECK_RET(aclsolverSormqr_bufferSize(handle, side, trans, m, n, k, nullptr, lda, nullptr, nullptr, ldc,
                                             &lwork) == ACLSOLVER_STATUS_SUCCESS,
                  LOG_PRINT("aclsolverSormqr_bufferSize failed.\n"); return -1);

        void *dA = nullptr, *dTau = nullptr, *dC = nullptr, *dWork = nullptr, *dInfo = nullptr;
        aclrtMalloc(&dA, static_cast<size_t>(lda) * k * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
        aclrtMalloc(&dTau, static_cast<size_t>(k) * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
        aclrtMalloc(&dC, static_cast<size_t>(ldc) * n * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
        aclrtMalloc(&dWork, static_cast<size_t>(lwork) * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
        aclrtMalloc(&dInfo, sizeof(int32_t), ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(aclrtMemcpy(dA, hA.size() * sizeof(float), hA.data(), hA.size() * sizeof(float),
                              ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS,
                  LOG_PRINT("Copy dA failed.\n"); return -1);
        CHECK_RET(aclrtMemcpy(dTau, hTau.size() * sizeof(float), hTau.data(), hTau.size() * sizeof(float),
                              ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS,
                  LOG_PRINT("Copy dTau failed.\n"); return -1);
        CHECK_RET(aclrtMemcpy(dC, hC.size() * sizeof(float), hC.data(), hC.size() * sizeof(float),
                              ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS,
                  LOG_PRINT("Copy dC failed.\n"); return -1);

        // Invoke aclsolverSormqr
        auto ret = aclsolverSormqr(handle, side, trans, m, n, k, reinterpret_cast<const float *>(dA), lda,
                                   reinterpret_cast<const float *>(dTau), reinterpret_cast<float *>(dC), ldc,
                                   reinterpret_cast<float *>(dWork), lwork, reinterpret_cast<int *>(dInfo));
        CHECK_RET(ret == ACLSOLVER_STATUS_SUCCESS, LOG_PRINT("aclsolverSormqr failed. ERROR: %d\n", ret); return ret);
        CHECK_RET(aclrtSynchronizeStream(stream) == ACL_SUCCESS,
                  LOG_PRINT("Stream synchronization failed.\n"); return -1);
        int32_t info = -1;
        CHECK_RET(aclrtMemcpy(&info, sizeof(info), dInfo, sizeof(info), ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS,
                  LOG_PRINT("Copy info failed.\n"); return -1);
        CHECK_RET(info == 0, LOG_PRINT("aclsolverSormqr info=%d\n", info); return -1);

        aclrtFree(dA); aclrtFree(dTau); aclrtFree(dC); aclrtFree(dWork); aclrtFree(dInfo);


        // Release resources
        aclsolverDestroy(handle);
        aclrtDestroyStream(stream);
        aclrtResetDevice(deviceId);
        aclFinalize();

        return 0;
    }
    ```
