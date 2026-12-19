# Sgeqrf

## Product Support

|Product             |  Supported  |
|:-------------------------|:----------:|
|  <term>Atlas 200I/500 A2 inference products</term>    |     ×    |
|  <term>Atlas inference products</term>    |     ×    |
|  <term>Atlas training products</term>    |     ×    |
|  <term>Atlas A3 training products/Atlas A3 inference products</term>   |     ×    |
|  <term>Atlas A2 training products/Atlas A2 inference products</term>     |     ×    |
|  <term>Ascend 950PR/Ascend 950DT</term>   |     √    |


Note: the kernel of this operator is located in `src/sgeqrf/arch35/`, and participates in compilation only when the SOC is ascend950 (see the architecture directory mechanism in `src/CMakeLists.txt`); other products do not provide the implementation of this API. The implementation and verification are completed on <term>Ascend 950PR</term>,
and <term>Ascend 950DT</term> of the same architecture reuses the same arch35 code.

## Upstream and Downstream APIs

The factorization result (Householder reflectors of Q + R factor) can be used by [constructing the explicit Q with Sorgqr](sorgqr.md), [applying Q with Sormqr](sormqr.md), and [solving least squares with Sgels](sgels.md); for the auxiliary API, see [Xlarft](xlarft.md).

## Function Description

- API function\
    aclsolverSgeqrf: performs QR factorization on a single-precision real matrix.

- Computation formula
    $$
    A = Q \cdot R
    $$
    where $A$ is a single-precision real matrix of order $m \times n$, $Q$ is an $m \times m$ orthogonal matrix, and $R$ is an $m \times n$ upper trapezoidal matrix (upper triangular matrix when $m=n$).
    $Q$ is not explicitly output, but given in the form of $k = \min(m, n)$ Householder reflectors
    $H(i) = I - \tau_i v_i v_i^T$, $Q = H(1) H(2) \cdots H(k)$.

- Example \
    The input "A" is (column-major order, $m = n = 2$, $lda = 2$):
    ```
    [ 3.0,  4.0
      4.0, -3.0]
    ```
    After invoking the "aclsolverSgeqrf" operator, \
    the elements in the output "A" whose row index is not greater than the column index constitute $R$, and the area below the diagonal stores the off-diagonal components of the reflector $v$ (the 1s on the diagonal are implicit and not stored). When $m<n$, all columns after column $m$ belong to $R$:
    ```
    R = [-5.0, 0.0
          0.0, -5.0]
    ```

    The output "TAU" is 2 reflector scalars. Under the LAPACK convention of this example, $v_1=(1,\ 0.5)$, $\tau_1=1.6$, and the second reflector degenerates ($\tau_2=0$, and in column-major order the second column of the output A is the second column of $R$):

    ```
    TAU = [ 1.6,  0.0 ]
    ```

    The orthogonal matrix can be explicitly constructed from the factors as $Q = H(1)H(2) = I - \tau_1 v_1 v_1^T$ (using [Sorgqr](sorgqr.md) or manual reconstruction):

    ```
    Q = [ -0.6, -0.8
          -0.8,  0.6 ]
    ```

    It satisfies $A=Q\cdot R$ and $Q^T Q=I$ (verifiable with numpy). \
    The sign convention is consistent with LAPACK sgeqrf, so repeated invocations with the same input produce <strong>bitwise identical</strong> results.

## Function Prototype
- Function definition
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
        <td align="left">Number of rows of matrix A, which must satisfy m >= 0; both entries are constrained by the UB capacity. The current configuration supports m <= 8192; when both m and n are non-zero and m > 8192, `_bufferSize` and the execution API return ACLSOLVER_STATUS_NOT_SUPPORTED with the same convention (the execution API additionally writes `devInfo = -1`); empty problems (either m or n equal to 0) are not subject to this limit and return successfully per the empty-problem note below</td>
    </tr>
    <tr>
        <td align="center">n</td>
        <td align="center">Input</td>
        <td align="left">Number of columns of matrix A, which must satisfy n >= 0</td>
    </tr>
    <tr>
        <td align="center">A</td>
        <td align="center">Input/Output</td>
        <td align="left">The input is matrix A, and the output upper triangle is R and the lower trapezoid is the Householder vectors<br>Only the FLOAT32 data type is supported, stored in <strong>column-major order</strong>, and the shape is [m, n]</td>
    </tr>
    <tr>
        <td align="center">lda</td>
        <td align="center">Input</td>
        <td align="left">The leading dimension of A, which must satisfy lda >= max(1, m); <strong>lda > m (padding) is allowed</strong></td>
    </tr>
    <tr>
        <td align="center">TAU</td>
        <td align="center">Output</td>
        <td align="left">Device-side output. Non-empty problems must pass in a non-null writable FLOAT32 buffer on the current Device, with a capacity of at least min(m, n) elements; nullptr can be passed for empty problems</td>
    </tr>
    <tr>
        <td align="center">Workspace</td>
        <td align="center">Input</td>
        <td align="left">Device-side workspace, with no fewer than Lwork elements</td>
    </tr>
    <tr>
        <td align="center">Lwork</td>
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
  - **Element magnitude window**: requires `5e-20 < max|A| < 1.8e19`. For performance, the panel factorization defers the normalization of reflectors to the end, which makes the usable range **bounded at both ends**: the intra-panel dot products are computed on vectors of ~max|A| magnitude, and the products reach max|A|² (hence the upper bound); while the stored reflector scalars are of magnitude 1/max|A|² (hence the lower bound). Outputs outside the window contain non-finite values, which the caller can detect, but no error code is returned. Both boundaries were measured on <term>Ascend 950PR</term>, with magnitudes of about √FLT_MAX and 1/√FLT_MAX respectively.
  - Both m and n are allowed to be 0 (empty problem): in that case, _bufferSize returns Lwork = 0, the main entry writes devInfo = 0 and returns successfully directly, without dispatching the kernel.
  - _bufferSize does not read A, and passing nullptr is allowed: the caller usually queries the size first and then allocates.
  - The -i semantics of devInfo follow the LAPACK convention, where i is the parameter number (excluding handle).
  - This implementation is a fused single MIX kernel (AIV performs panel factorization and T recurrence, and AIC performs trailing updates), and does not depend on the explicit Q.

- Invocation implementation
    Invokes the kernel function using the kernel invocation syntax <<<>>>.

## Return Values

Both entries return `aclsolverStatus_t`:

| Return Value | Trigger Condition |
|---|---|
| `ACLSOLVER_STATUS_SUCCESS` | The query returns Lwork or the factorization has been submitted; it does not mean the asynchronous numerical computation necessarily succeeds (devInfo must be read after synchronization) |
| `ACLSOLVER_STATUS_HANDLE_IS_NULLPTR` | Main entry only: the handle is nullptr |
| `ACLSOLVER_STATUS_INVALID_VALUE` | Invalid parameters (nullptr `devInfo`, `CheckShape` shape not satisfied, and so on; the main entry additionally writes `devInfo = -i`, and handle is not counted in the numbering); the main entry additionally includes a handle not bound to a stream |
| `ACLSOLVER_STATUS_NOT_SUPPORTED` | With both m and n non-zero, m exceeds the row count upper limit supported by the current kernel (see the m parameter row, with the same convention for both entries; the main entry writes `devInfo = -1` first in this branch before returning); empty problems never trigger this return value |
| `ACLSOLVER_STATUS_INTERNAL_ERROR` | Main entry only: obtaining platform information fails or the AIC core count is 0 |
| `ACLSOLVER_STATUS_MAPPING_ERROR` | Main entry only: writing `devInfo = 0` on the empty problem path fails |
| `ACLSOLVER_STATUS_EXECUTION_FAILED` | Main entry only: thread-level error after kernel dispatch (`aclrtPeekAtLastError`; this path does not write devInfo) |

`_bufferSize` explicitly casts `(void)handle` (the size query is unrelated to handle/stream), and the query can still succeed when the handle is null; it has no devInfo parameter, and parameter errors are expressed only by the return code.

## Invocation Example
- Complete code example: [aclsolverSgeqrf example](../../tests/sgeqrf/sgeqrf_test.cpp)
- Core invocation steps:

    ```
    #include <algorithm>
    #include "acl/acl.h"
    #include "cann_ops_solver.h"

    #include <cstdio>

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


        // Release resources
        aclsolverDestroy(handle);
        aclrtDestroyStream(stream);
        aclrtResetDevice(deviceId);
        aclFinalize();

        return status;
    }
    ```
