# SSgels

## Product Support

|Product             |  Supported  |
|:-------------------------|:----------:|
|  <term>Atlas 200I/500 A2 inference products</term>    |     ×    |
|  <term>Atlas inference products</term>    |     ×    |
|  <term>Atlas training products</term>    |     ×    |
|  <term>Atlas A3 training products/Atlas A3 inference products</term>   |     ×    |
|  <term>Atlas A2 training products/Atlas A2 inference products</term>     |     ×    |
|  <term>Ascend 950PR/Ascend 950DT</term>   |     √    |


Note: the kernel of this operator is located in `src/sgels/arch35/`, and participates in compilation only when the SOC is ascend950 (see the architecture directory mechanism in `src/CMakeLists.txt`); other products do not provide the implementation of this API. The implementation and verification are completed on <term>Ascend 950PR</term>,
and <term>Ascend 950DT</term> of the same architecture reuses the same arch35 code.

## Upstream and Downstream APIs

Internally implemented through [Sgeqrf factorization](sgeqrf.md) + [applying Q with Sormqr](sormqr.md) + back substitution; see [CCgels](ccgels.md) for the complex version.

## Function Description

- API function\
    aclsolverSSgels: solves an overdetermined linear least squares problem.

- Computation formula
    $$
    \min_X \lVert A X - B \rVert_F, \qquad A \in \mathbb{R}^{m \times n},\ m \ge n
    $$
    For a full column rank matrix, first compute $A = Q R$, take the first $n$ rows of $R$ to obtain the $n \times n$ upper triangular matrix $R_1$, and then solve $R_1 X = (Q^T B)(1{:}n, :)$ through back substitution.

- Example \
    The input "dA" is the order-4 coefficient matrix $A_0$ of the same matrix as in the [Sgetrf example](sgetrf.md), and "dB" is the right-hand side:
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

    The input "m" is: 4, the input "n" is: 4, and the input "nrhs" is: 1. \
    After invoking the "aclsolverSSgels" operator, \
    the output "dX" is the $n \times nrhs$ least squares solution (when $A_0$ is a square invertible matrix, it is consistent with the solution of the linear system $A_0 X=B$):

    ```
    [  3.0
      -1.0
      -1.0
       3.0 ]
    ```

    The content of "dA" is overwritten by the factorization result, "dB" is <strong>not modified</strong>, and "niter" is always 0 (direct solving path).
    The values satisfy $\min_X \lVert A_0 X - dB \rVert_2$ (verifiable with numpy).

## Function Prototype
- Function definition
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
        <td align="left">Number of rows of A, which must satisfy m >= n >= 0 and, for non-empty problems, m <= 4096; when over the limit, both entries return ACLSOLVER_STATUS_INVALID_VALUE</td>
    </tr>
    <tr>
        <td align="center">n</td>
        <td align="center">Input</td>
        <td align="left">Number of columns of A, which must satisfy n >= 0 and, for non-empty problems, n <= 4096; when over the limit, both entries return ACLSOLVER_STATUS_INVALID_VALUE</td>
    </tr>
    <tr>
        <td align="center">nrhs</td>
        <td align="center">Input</td>
        <td align="left">Number of right-hand sides, which must satisfy nrhs >= 0; when m, n, and nrhs are all non-zero, nrhs <= 128 must also be satisfied, and when over the limit, both entries return ACLSOLVER_STATUS_INVALID_VALUE (the main entry writes dinfo = -3)</td>
    </tr>
    <tr>
        <td align="center">dA</td>
        <td align="center">Input/Output</td>
        <td align="left">Coefficient matrix, <strong>whose content is destroyed by the factorization result</strong><br>Only the FLOAT32 data type is supported, <strong>column-major order</strong>, and the shape is [m, n]</td>
    </tr>
    <tr>
        <td align="center">ldda</td>
        <td align="center">Input</td>
        <td align="left">The leading dimension of dA, which must satisfy ldda >= max(1, m)</td>
    </tr>
    <tr>
        <td align="center">dB</td>
        <td align="center">Input</td>
        <td align="left">Right-hand side matrix, <strong>read-only and not modified</strong><br>Only the FLOAT32 data type is supported, <strong>column-major order</strong>, and the shape is [m, nrhs]</td>
    </tr>
    <tr>
        <td align="center">lddb</td>
        <td align="center">Input</td>
        <td align="left">The leading dimension of dB, which must satisfy lddb >= max(1, m)</td>
    </tr>
    <tr>
        <td align="center">dX</td>
        <td align="center">Output</td>
        <td align="left">Least squares solution, with shape [n, nrhs], <strong>column-major order</strong><br>For non-empty problems its storage range must not overlap dB or dA (returns ACLSOLVER_STATUS_INVALID_VALUE; dinfo = -8)</td>
    </tr>
    <tr>
        <td align="center">lddx</td>
        <td align="center">Input</td>
        <td align="left">The leading dimension of dX, which must satisfy lddx >= max(1, n)</td>
    </tr>
    <tr>
        <td align="center">dwork</td>
        <td align="center">—</td>
        <td align="left">Exists only in the _bufferSize signature, reserved for API shape compatibility, not read or written, and nullptr can be passed</td>
    </tr>
    <tr>
        <td align="center">dWorkspace</td>
        <td align="center">Input</td>
        <td align="left">Device-side workspace, with no fewer than lwork_bytes bytes</td>
    </tr>
    <tr>
        <td align="center">lwork_bytes</td>
        <td align="center">Input/Output</td>
        <td align="left">An output for _bufferSize and an input for the main entry; the unit is <strong>bytes</strong></td>
    </tr>
    <tr>
        <td align="center">niter</td>
        <td align="center">Output</td>
        <td align="left">Host-side int32: the number of refinement iterations. This implementation is a direct QR solution and is <strong>always 0</strong>; it <strong>cannot be nullptr</strong> (if null, dinfo = -12 is written and ACLSOLVER_STATUS_INVALID_VALUE is returned)</td>
    </tr>
    <tr>
        <td align="center">dinfo</td>
        <td align="center">Output</td>
        <td align="left">Device-side int32: 0 is written on success, and -i is written when the i-th parameter is invalid (handle is not counted)<br><strong>It cannot be nullptr</strong> (if null, ACLSOLVER_STATUS_INVALID_VALUE is returned and no output is written)</td>
    </tr>
    </table>

- Operator constraints:
  - **Element magnitude window**: the internal QR has the same constraint as aclsolverSgeqrf, requiring `5e-20 < max|dA| < 1.8e19`.
  - **Full column rank assumption**: A must have full column rank (`rank(A)=n`). The implementation does not perform rank-deficiency detection; if the R obtained by QR contains an exactly zero diagonal element, back substitution produces Inf/NaN in the affected dX columns per IEEE semantics, and dinfo does not report rank deficiency. The caller needs to check the finiteness of dX by itself.
  - Only the overdetermined/square case <strong>m >= n</strong> is supported; m < n returns a parameter error.
  - When any of m, n, or nrhs is 0, lwork_bytes = 0, and the main entry writes dinfo = 0 and returns successfully.
  - Both entries apply the limits of 4096 for m and n and 128 for nrhs only when m, n, and nrhs are all non-zero.
  - For non-empty problems, <strong>the storage range of dX must not overlap dB or dA</strong> (computed as ld times the column count; returns ACLSOLVER_STATUS_INVALID_VALUE, dinfo = -8); dB is a read-only input and is internally copied into the workspace as a whole block first; overlap with dA overwrites QR factors.
  - Internally implemented in three steps: aclsolverSgeqrf -> aclsolverSormqr(LEFT, OP_T) -> upper triangular back substitution, with the first two steps directly invoking the public APIs of this repository.
  - Internally, this API sequentially executes QR factorization, orthogonal transformation, and back substitution on the same stream, and reuses the stage temporary areas in the workspace. The caller must ensure that the workspace remains valid before the tasks in the stream complete, and avoid other unsynchronized streams accessing the area at the same time.

- Invocation implementation
    Invokes the kernel function using the kernel invocation syntax <<<>>>.

## Return Values

Both entries return `aclsolverStatus_t`:

| Return Value | Trigger Condition |
|---|---|
| `ACLSOLVER_STATUS_SUCCESS` | The query returns lwork_bytes or the solving has been submitted; it does not mean the asynchronous numerical computation necessarily succeeds (dinfo must be read after synchronization) |
| `ACLSOLVER_STATUS_HANDLE_IS_NULLPTR` | The handle is nullptr (checked by both entries, sgels_host.cpp:163/:294) |
| `ACLSOLVER_STATUS_INVALID_VALUE` | Invalid parameters (nullptr `dinfo`/`lwork_bytes`, `CheckShape` shape not satisfied, dX overlapping with dA/dB, insufficient workspace, and so on; the main entry additionally writes `dinfo = -i`, and handle is not counted in the numbering); the main entry additionally includes a handle not bound to a stream |
| `ACLSOLVER_STATUS_INTERNAL_ERROR` | Main entry only: platform resource query fails (AIC core count is 0, and so on) |
| `ACLSOLVER_STATUS_EXECUTION_FAILED` | Main entry only: thread-level error after kernel dispatch |
| `ACLSOLVER_STATUS_MAPPING_ERROR` | Main entry only: `aclrtMemcpyAsync` fails to enqueue the device-to-device copy of `B` into the workspace, or `aclrtMemcpy` fails to write zero to `dinfo` for an empty problem |

Different from the same-family sgeqrf/sorgqr/sormqr: `_bufferSize` also checks that the handle is non-null (sgels_host.cpp:163, whose internal PlanWorkspace passes through the sub-queries); it has no dinfo parameter, and parameter errors are expressed only by the return code.

## Invocation Example
- Complete code example: [aclsolverSSgels example](../../tests/sgels/sgels_test.cpp)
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

        // Construct the input data (column-major order)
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

        // Invoke aclsolverSSgels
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


        // Release resources
        aclsolverDestroy(handle);
        aclrtDestroyStream(stream);
        aclrtResetDevice(deviceId);
        aclFinalize();

        return 0;
    }
    ```
