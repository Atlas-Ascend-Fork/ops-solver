# Cgeqrf

## Product Support

|Product             |  Supported  |
|:-------------------------|:----------:|
|  <term>Atlas 200I/500 A2 inference products</term>    |     ×    |
|  <term>Atlas inference products</term>    |     ×    |
|  <term>Atlas training products</term>    |     ×    |
|  <term>Atlas A3 training products/Atlas A3 inference products</term>   |     √    |
|  <term>Atlas A2 training products/Atlas A2 inference products</term>     |     √    |
|  <term>Ascend 950PR/Ascend 950DT</term>   |     √    |


## Upstream and Downstream APIs

The factorization result can be used by [constructing the explicit Q with Cungqr](cungqr.md), [applying Q with Cunmqr](cunmqr.md), and [solving least squares with CCgels](ccgels.md); see [Sgeqrf](sgeqrf.md) for the real version.

## Function Description

- API function\
    aclsolverCgeqrf: performs QR factorization on a single-precision complex matrix.

- Computation formula

    $$
    A = Q \cdot R
    $$

    where $A$ is a single-precision complex matrix of order $m \times n$, $Q$ is a unitary matrix, and $R$ is an $m \times n$ upper trapezoidal matrix (upper triangular matrix when $m=n$), satisfying $Q^H Q = I$.
    This API represents the Q matrix using Householder reflections. The output R matrix and the Householder vectors of the Q matrix are stored merged in $A$, and the Householder reflection coefficients are stored in $tau$.

- Example

    The following is a mathematical example of a single-precision complex matrix, where complex numbers are represented in the form of `real part + imaginary part i`.

    The input "A" is:

    ```
    [ 1.0+1.0i,  -0.8-3.6i
    1.0-1.0i,   0.6+0.2i ]
    ```

    The input "m" is: 2\
    The input "n" is: 2\
    After invoking the "aclsolverCgeqrf" operator, \
    the output "A" stores the Householder vectors of the R matrix and Q matrix merged:

    ```
    [ -2.0+0.0i,  2.0+1.0i
      0.2-0.4i, -3.0+0.0i ]
    ```

    The output "tau" is the Householder reflection coefficients:

    ```
    [ 1.5+0.5i, 2.0+0.0i ]
    ```

    From the preceding compact storage and tau, the unitary matrix Q can be explicitly constructed (using [Cungqr](cungqr.md) or manually rebuilt by
    $H_k = I-\tau_k v_k v_k^H$). Under the LAPACK convention of this example:

    ```
    Q = [ -0.5-0.5i,  0.1+0.7i
          -0.5+0.5i, -0.7+0.1i ]
    ```

    The preceding values are used to illustrate the compact storage format. Actual floating-point computation may have rounding differences, and a legitimate Householder phase may also differ. The factorization should be verified through $A=Q\cdot R$ and $Q^H Q=I$, instead of requiring all coefficients to be identical element by element (the Q in this example already satisfies the two invariants, and can be verified with numpy).

## A2/A3 API

The following prototype and parameters apply to A2/A3. 950DT/PR uses the workspace API later on this page.

## Function Prototype

- Function definition

    ```
    aclError aclsolverCgeqrf(
        aclsolverHandle_t handle,
        const int64_t m,
        const int64_t n,
        std::complex<float> *A,
        const int64_t lda,
        std::complex<float> *tau,
        int32_t *info);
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
        <td align="left">Solver handle, created through aclsolverCreate, and <strong>must</strong> have bound a non-null stream through aclsolverSetStream (if not bound, <code>ACL_ERROR_INVALID_PARAM</code> is returned, and it does not fall back to the default stream)</td>
    </tr>
    <tr>
        <td align="center">m</td>
        <td align="center">Input</td>
        <td align="left">Number of rows of matrix A, which must satisfy `1 &lt;= m &lt;= INT32_MAX`; if m does not satisfy this range, `ACL_ERROR_INVALID_PARAM` is returned</td>
    </tr>
    <tr>
        <td align="center">n</td>
        <td align="center">Input</td>
        <td align="left">Number of columns of matrix A, which must satisfy `1 &lt;= n &lt;= INT32_MAX`; if n does not satisfy this range, `ACL_ERROR_INVALID_PARAM` is returned</td>
    </tr>
    <tr>
        <td align="center">A</td>
        <td align="center">Input/Output</td>
        <td align="left">The input is matrix A, and the output is the Householder vectors of the R matrix and Q matrix, stored merged in A<br>Only the COMPLEX64 data type is supported. The ND data format is supported, the shape is [m, n], and the matrix is stored in column-major order</td>
    </tr>
    <tr>
        <td align="center">lda</td>
        <td align="center">Input</td>
        <td align="left">The leading dimension of A. In column-major order, it is the element span between the first elements of adjacent columns</td>
    </tr>
    <tr>
        <td align="center">tau</td>
        <td align="center">Output</td>
        <td align="left">Householder reflection coefficients of the Q matrix<br>The COMPLEX64 data type is supported, the ND data format is supported, and the shape is [min(m,n)]</td>
    </tr>
    <tr>
        <td align="center">info</td>
        <td align="center">Output</td>
        <td align="left">Factorization result information<br>The int32_t data type is supported</td>
    </tr>
    </table>

- Operator constraints:
  - `m` and `n` must be greater than 0 and not exceed `INT32_MAX`. Empty matrices are not supported, and `ACL_ERROR_INVALID_PARAM` is returned when m or n is 0.
  - The A2/A3 kernel internally computes products such as zero checks and planar offsets as int32. For combinations where `align128(m) * align128(n)` exceeds
    `INT32_MAX`, the entry deterministically returns `ACL_ERROR_INVALID_PARAM`; behavior within the range remains unchanged.
  - `A`, `tau`, and `info` must be non-null Host pointers. Among them, the `info` parameter is actually not enabled in the current version, and the factorization result is not written to it.
  - The input matrix A is stored in column-major order.

- Return value: `ACL_SUCCESS` is returned when parameter validation passes and the factorization succeeds; `ACL_ERROR_INVALID_PARAM` is returned when parameters are invalid (including the handle not bound to a stream). Other runtime or stream errors are returned as the actual error codes.

- Invocation implementation

    Invokes the kernel function using the kernel invocation syntax <<<>>>.

## Invocation Example

- For the seven-parameter C++ API of Atlas A2/A3, see the invocation snippet below. The build target of the in-repo file test cgeqrf_test.cpp is generated only on Ascend 950. The [sample build and run instructions](../../tests/cgeqrf/README_en.md) list the respective verification entries of the two platforms.

- Core invocation steps:

    ```
    #include <vector>
    #include <complex>
    #include <algorithm>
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

        // Construct the input data
        int64_t m = 4;
        int64_t n = 4;
        size_t aMatrixFileSize = m * n * sizeof(std::complex<float>);
        std::complex<float>* A;
        aclrtMallocHost((void**)(&A), aMatrixFileSize);
        // Fill the A matrix data...

        size_t tauFileSize = std::min(m, n) * sizeof(std::complex<float>);
        std::complex<float>* tau;
        aclrtMallocHost((void**)(&tau), tauFileSize);

        int32_t info = 0;

        // Invoke aclsolverCgeqrf
        auto ret = aclsolverCgeqrf(handle, m, n, A, m, tau, &info);
        CHECK_RET(ret == ACL_SUCCESS,
                  LOG_PRINT("aclsolverCgeqrf failed. ERROR: %d\n", ret);
                  return ret);

        // Release resources
        aclrtFreeHost(tau);
        aclrtFreeHost(A);
        aclsolverDestroy(handle);
        aclrtDestroyStream(stream);
        aclrtResetDevice(deviceId);
        aclFinalize();

        return 0;
    }
    ```


## 950DT/PR API

The following C APIs with workspace apply to Ascend 950DT/PR, and must not be mixed with the preceding A2/A3 seven-parameter C++ API.

## Function Prototype

```c
aclsolverStatus_t aclsolverCgeqrf_bufferSize(
    aclsolverHandle_t handle, int m, int n, aclsolverFloatComplex *A, int lda, int *Lwork);

aclsolverStatus_t aclsolverCgeqrf(
    aclsolverHandle_t handle, int m, int n, aclsolverFloatComplex *A, int lda,
    aclsolverFloatComplex *TAU, aclsolverFloatComplex *Workspace, int Lwork, int *devInfo);
```

## Parameter Description

| Parameter | Location | Description |
| --- | --- | --- |
| handle | Host | A non-null handle created by `aclsolverCreate`; its stream is used |
| m, n | Host scalar | Non-negative numbers of rows and columns; square, tall-skinny, and wide-flat matrices are supported |
| A | Device input/output | COMPLEX64 column-major. Element `(r,c)` is located at `A[r+c*lda]` |
| lda | Host scalar | `lda >= max(1,m)`; padding remains unchanged |
| TAU | Device output | Length at least `min(m,n)`, and must not overlap with A or workspace |
| Workspace | Device workspace | Allocated according to the bufferSize query result this time, using `aclrtMalloc`; when the query returns `Lwork=0`, `nullptr` can be passed |
| Lwork | Host | An output pointer for query; the number of complex elements of the workspace for computation, in the unit of 8 bytes |
| devInfo | Device output | One INT32; 0 indicates success, `-i` indicates an invalid parameter, and parameter numbering does not count handle. It cannot be nullptr (if null, `ACLSOLVER_STATUS_INVALID_VALUE` is returned and no output is written; devInfo is the 8th non-handle parameter) |

## Constraints and Status

- The data type is `aclsolverFloatComplex {real, imag}` of two consecutive FLOAT32 values; broadcasting or row-major order is not supported.
- The guaranteed task range is valid combinations of `m,n` from 1 to 4096, and empty problems are additionally handled. Larger dimensions are not an acceptance guarantee of this task. When the number of complex elements of the workspace exceeds the int representable range, both bufferSize and the execution entry deterministically return `ACLSOLVER_STATUS_INVALID_VALUE` (bufferSize rejects through overflow protection in the query chain, and the execution entry rejects through capacity validation); other over-limit shapes are executed according to the actual kernel capability (may succeed or fail due to internal resource limits), with no deterministic rejection promise.
- When `m=0` or `n=0`, info=0 is written successfully, and A and TAU are allowed to be empty; lda must still be valid, and devInfo must be writable.
- Inputs of non-empty problems must be finite complex numbers. Non-finite inputs, invalid parameters, or an insufficient workspace return
  `ACLSOLVER_STATUS_INVALID_VALUE`, and the corresponding negative number is written when info is writable.
- A null handle returns the existing `ACLSOLVER_STATUS_HANDLE_IS_NULLPTR`; invocation on unsupported architectures returns `ACLSOLVER_STATUS_ARCH_MISMATCH`.
- bufferSize does not perform factorization or read Device data; during a query, A does not participate in size derivation (neither its contents are read nor its address), and nullptr can be passed (two-phase usage can query the workspace size before allocating A, consistent with the bufferSize convention of real-valued interfaces such as sgeqrf); the execution entry's non-null check on A remains unchanged. Computation does not allocate a hidden Device workspace.
- To satisfy the requirement of synchronously returning the status, the input finiteness check synchronizes the caller's stream; subsequent computation and info writing
  use the same stream. Before reading results or releasing related Device memory, the caller should synchronize this stream.
- The core computation is completed on AI Core, and compensated HF32 is used for block updates; no CPU computation fallback is used.

## Input Check and Synchronization Overhead

Before dispatching the main computation, the non-null computation path first scans the actually used inputs on the device side to check NaN/Inf,
then synchronizes the stream corresponding to the handle, and copies the 4-byte check result to the Host, so as to synchronously return
`ACLSOLVER_STATUS_INVALID_VALUE`. This synchronization also waits for previously queued tasks on the same stream,
so the invocation is not fully asynchronous; the main computation is still dispatched on the same stream, and API return does not mean the main computation is complete.
Empty problem and parameter rejection paths do not perform this scan.

The scan adds read overhead related to the number of valid input elements; leading-dimension padding and the
implicit diagonal/upper triangle of reflectors are not valid inputs. For large matrices, evaluate both the proportion of the scan kernel and the full invocation duration.
Kernel performance statistics should include the check kernel; counting only the main computation underestimates the cost. Kernel duration does not include
the full overhead of Host waiting and D2H readback, so end-to-end latency cannot be claimed to be the same based on it.
Currently, no switch is provided to skip the check, so as to maintain the error return contract for non-finite inputs.

## Invocation and Testing

First create the handle and set the stream, then query Lwork and allocate a Device workspace of `Lwork*sizeof(aclsolverFloatComplex)`
bytes, invoke the computation API and synchronize the stream, and finally copy devInfo and the output to the Host for checking.
The public header file supports C invocation; for a complete resource management example, see
[profile_case.cpp](../../tests/complex_qr/profile_case.cpp), and for correctness and performance commands, see the
[Test Description](../../tests/complex_qr/README.md).

Generating Q from the reflectors uses [Cungqr](cungqr.md), and applying Q uses [Cunmqr](cunmqr.md).
