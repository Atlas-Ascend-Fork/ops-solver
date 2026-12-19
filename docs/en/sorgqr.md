# Sorgqr

## Product Support

|Product             |  Supported  |
|:-------------------------|:----------:|
|  <term>Atlas 200I/500 A2 inference products</term>    |     ×    |
|  <term>Atlas inference products</term>    |     ×    |
|  <term>Atlas training products</term>    |     ×    |
|  <term>Atlas A3 training products/Atlas A3 inference products</term>   |     ×    |
|  <term>Atlas A2 training products/Atlas A2 inference products</term>     |     ×    |
|  <term>Ascend 950PR/Ascend 950DT</term>   |     √    |


Note: the kernel of this operator is located in `src/sorgqr/arch35/`, and participates in compilation only when the SOC is ascend950 (see the architecture directory mechanism in `src/CMakeLists.txt`); other products do not provide the implementation of this API. The implementation and verification are completed on <term>Ascend 950PR</term>,
and <term>Ascend 950DT</term> of the same architecture reuses the same arch35 code.

## Upstream and Downstream APIs

The input reflectors come from the [Sgeqrf factorization](sgeqrf.md); for applying Q to a matrix, see [Sormqr](sormqr.md); for direct least squares solving, see [Sgels](sgels.md).

## Function Description

- API function\
    aclsolverSorgqr: expands the Householder representation produced by Sgeqrf into the first n columns of the explicit orthogonal matrix Q.

- Computation formula
    $$
    Q = H(1) H(2) \cdots H(k), \quad H(i) = I - \tau_i v_i v_i^T
    $$
    The output is the first $n$ columns of $Q$ ($m \times n$), overwriting A in place.

- Example \
    The inputs "A" and "tau" are the outputs of the [Sgeqrf example](sgeqrf.md) for the matrix $A=\begin{bmatrix} 3 & 4 \\ 4 & -3 \end{bmatrix}$ (column-major compact storage and TAU=[1.6, 0.0]), \
    the input "m" is: 2, the input "n" is: 2, and the input "k" is: 2. \
    After invoking the "aclsolverSorgqr" operator, "A" is overwritten with the first $n$ columns of $Q$, satisfying $Q^T Q = I$:

    ```
    Q = [ -0.6, -0.8
          -0.8,  0.6 ]
    ```

    It is element-by-element consistent with the Q given by the [Sgeqrf example](sgeqrf.md) (verifiable with numpy for $A = QR$). \
    When $k = 0$, the result is the first $n$ columns of the identity matrix, and is <strong>explicitly written</strong> (consistent with LAPACK sorgqr).

## Function Prototype
- Function definition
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
        <td align="center">m</td>
        <td align="center">Input</td>
        <td align="left">Number of rows of Q, which must satisfy m >= 0; for non-empty problems (n > 0), m must be at most 4096 (ACLSOLVER_STATUS_NOT_SUPPORTED is returned when over the limit); empty problems (n = 0) are not subject to this limit and return successfully per the empty-problem note below</td>
    </tr>
    <tr>
        <td align="center">n</td>
        <td align="center">Input</td>
        <td align="left">Number of columns of Q, which must satisfy 0 <= n <= m</td>
    </tr>
    <tr>
        <td align="center">k</td>
        <td align="center">Input</td>
        <td align="left">Number of reflectors, which must satisfy 0 <= k <= n</td>
    </tr>
    <tr>
        <td align="center">A</td>
        <td align="center">Input/Output</td>
        <td align="left">The input is the Householder representation of Sgeqrf, and the output is overwritten with the first n columns of Q<br>Only the FLOAT32 data type is supported, stored in <strong>column-major order</strong></td>
    </tr>
    <tr>
        <td align="center">lda</td>
        <td align="center">Input</td>
        <td align="left">The leading dimension of A, which must satisfy lda >= max(1, m); lda > m is allowed</td>
    </tr>
    <tr>
        <td align="center">tau</td>
        <td align="center">Input</td>
        <td align="left">The k reflector scalars output by Sgeqrf<br>Only the FLOAT32 data type is supported</td>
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
        <td align="left">Device-side int32: 0 is written on success, and -i is written when the i-th parameter is invalid (handle is not counted)<br><strong>It cannot be nullptr</strong> (if null, ACLSOLVER_STATUS_INVALID_VALUE is returned)</td>
    </tr>
    </table>

- Operator constraints:
  - The input must be the output of Sgeqrf (the Householder representation), <strong>not</strong> an unfactorized matrix.
  - Only n = 0 (including m = n = 0) is an empty problem, in which case lwork = 0, and the main entry writes devInfo = 0 and returns successfully directly; m = 0 with n > 0 does not satisfy n <= m and returns a parameter error.
  - _bufferSize does not read A or tau, and passing nullptr is allowed.
  - Internally, deterministic K partitioning is used for the narrow GEMM where "the number of output tiles is less than the number of AIC cores" (each portion writes an independent partial, and AIV reduces in a fixed order without atomic addition), so multiple runs with the same input produce bitwise identical results.

- Invocation implementation
    Invokes the kernel function using the kernel invocation syntax <<<>>>.

## Return Values

Both entries return `aclsolverStatus_t`:

| Return Value | Trigger Condition |
|---|---|
| `ACLSOLVER_STATUS_SUCCESS` | The query returns Lwork or Q generation has been submitted; it does not mean the asynchronous numerical computation necessarily succeeds (devInfo must be read after synchronization) |
| `ACLSOLVER_STATUS_HANDLE_IS_NULLPTR` | Main entry only: the handle is nullptr |
| `ACLSOLVER_STATUS_INVALID_VALUE` | Invalid parameters (nullptr `lwork`, `CheckShape` shape not satisfied, lwork less than the queried value, and so on; the main entry additionally writes `devInfo = -i`, and handle is not counted in the numbering); the main entry additionally includes a handle not bound to a stream |
| `ACLSOLVER_STATUS_NOT_SUPPORTED` | For non-empty problems (n > 0), m exceeds the current kernel upper limit ORGQR_MAX_ROWS (see the m parameter row, with the same convention for both entries); empty problems never trigger this return value |
| `ACLSOLVER_STATUS_INTERNAL_ERROR` | Main entry only: platform resource query fails (core count is 0, and so on) |
| `ACLSOLVER_STATUS_EXECUTION_FAILED` | Main entry only: thread-level error after kernel dispatch |
| `ACLSOLVER_STATUS_MAPPING_ERROR` | Main entry only: WriteInfo fails to write the device info |

`_bufferSize` explicitly casts `(void)handle` (the size query is unrelated to handle/stream, sorgqr_host.cpp:146), and the query can still succeed when the handle is null; it has no devInfo parameter, and parameter errors are expressed only by the return code.

## Invocation Example
- Complete code example: [aclsolverSorgqr example](../../tests/sorgqr/sorgqr_test.cpp)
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

    int32_t main(int32_t argc, char *argv[])
    {
        // Fixed usage. ACL initialization and resource application; any failing step goes uniformly to cleanup, releasing by completed steps in a centralized manner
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

        // Create the solver handle and set the stream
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

        // Construct the initialized column-major matrix, and first generate the valid Householder representation and tau with aclsolverSgeqrf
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

        // First factor out the Householder representation (the output of aclsolverSgeqrf is the input of aclsolverSorgqr)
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

        // Invoke aclsolverSorgqr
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
        // Centralized release: release the device buffers and handle first, then destroy the stream (consistent with the cpotrf.md example)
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
