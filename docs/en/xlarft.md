# Xlarft

## Product Support

|Product             |  Supported  |
|:-------------------------|:----------:|
|  <term>Atlas 200I/500 A2 inference products</term>    |     ×    |
|  <term>Atlas inference products</term>    |     ×    |
|  <term>Atlas training products</term>    |     ×    |
|  <term>Atlas A3 training products/Atlas A3 inference products</term>   |     ×    |
|  <term>Atlas A2 training products/Atlas A2 inference products</term>     |     ×    |
|  <term>Ascend 950PR/Ascend 950DT</term>   |     √    |


Note: the kernel of this operator is located in `src/xlarft/arch35/`, and participates in compilation only when the SOC is ascend950 (see the architecture directory mechanism in `src/CMakeLists.txt`); other products do not provide the implementation of this API. The implementation and verification are completed on <term>Ascend 950PR</term>,
and <term>Ascend 950DT</term> of the same architecture reuses the same arch35 code.

## Upstream and Downstream APIs

This API is an auxiliary API of the QR factorization family — it constructs the block T matrix from the Householder reflectors output by [Sgeqrf](sgeqrf.md), for use when [Sormqr](sormqr.md) applies Q in blocked form.

## Function Description

- API function\
    aclsolverXlarft: constructs the triangular factor T of a block reflector.

- Computation formula
    $$
    H(1) H(2) \cdots H(k) = I - V T V^T \quad (direct = FORWARD,\ T\ \text{upper triangular})
    $$
    $$
    H(k) \cdots H(2) H(1) = I - V T V^T \quad (direct = BACKWARD,\ T\ \text{lower triangular})
    $$
    where $V$ is $n \times k$, column-major, with the <strong>unit diagonal implicit and not stored</strong>: column $i$ is 1 at row $i$ (FORWARD)
    or row $n-k+i$ (BACKWARD), and the elements on the other side of that 1 are not read.

- Example \
    The inputs "V" and "tau" are a set of reflectors, "n" is the order of the block reflector, and "k" is the number of reflectors. \
    Take direct = ACLSOLVER_DIRECT_FORWARD and storev = ACLSOLVER_STOREV_COLUMNWISE. \
    After invoking the "aclsolverXlarft" operator, the <strong>upper triangle</strong> of "T" is written as the triangular factor,
    and the lower triangle is <strong>retained as is</strong> (consistent with LAPACK slarft, writing only the referenced half).

## Function Prototype
- Function definition
    ```
    aclsolverStatus_t aclsolverXlarft_bufferSize(
        aclsolverHandle_t handle,
        aclsolverParams_t params,
        aclsolverDirectMode_t direct,
        aclsolverStorevMode_t storev,
        int64_t n,
        int64_t k,
        aclsolverDataType_t dataTypeV,
        const void *V,
        int64_t ldv,
        aclsolverDataType_t dataTypeTau,
        const void *tau,
        aclsolverDataType_t dataTypeT,
        void *T,
        int64_t ldt,
        aclsolverDataType_t computeType,
        size_t *workspaceInBytesOnDevice,
        size_t *workspaceInBytesOnHost);

    aclsolverStatus_t aclsolverXlarft(
        aclsolverHandle_t handle,
        aclsolverParams_t params,
        aclsolverDirectMode_t direct,
        aclsolverStorevMode_t storev,
        int64_t n,
        int64_t k,
        aclsolverDataType_t dataTypeV,
        const void *V,
        int64_t ldv,
        aclsolverDataType_t dataTypeTau,
        const void *tau,
        aclsolverDataType_t dataTypeT,
        void *T,
        int64_t ldt,
        aclsolverDataType_t computeType,
        void *bufferOnDevice,
        size_t workspaceInBytesOnDevice,
        void *bufferOnHost,
        size_t workspaceInBytesOnHost);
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
        <td align="center">params</td>
        <td align="center">Input</td>
        <td align="left">nullptr must be passed: this implementation does not provide a parameter object, and passing non-null returns a parameter error</td>
    </tr>
    <tr>
        <td align="center">direct</td>
        <td align="center">Input</td>
        <td align="left">ACLSOLVER_DIRECT_FORWARD or ACLSOLVER_DIRECT_BACKWARD, <strong>both are supported</strong></td>
    </tr>
    <tr>
        <td align="center">storev</td>
        <td align="center">Input</td>
        <td align="left"><strong>Only</strong> ACLSOLVER_STOREV_COLUMNWISE is supported; passing ROWWISE returns ACLSOLVER_STATUS_INVALID_VALUE</td>
    </tr>
    <tr>
        <td align="center">n</td>
        <td align="center">Input</td>
        <td align="left">The order of the block reflector, which must satisfy n >= k >= 0; non-empty problems (k > 0) also require n <= 4096</td>
    </tr>
    <tr>
        <td align="center">k</td>
        <td align="center">Input</td>
        <td align="left">The number of reflectors (also the order of T), which must satisfy 0 <= k <= min(n, 256); values above 256 return ACLSOLVER_STATUS_NOT_SUPPORTED</td>
    </tr>
    <tr>
        <td align="center">dataTypeV / dataTypeTau / dataTypeT / computeType</td>
        <td align="center">Input</td>
        <td align="left"><strong>All four support only</strong> ACLSOLVER_R_32F; if any of them is not, ACLSOLVER_STATUS_NOT_SUPPORTED is returned</td>
    </tr>
    <tr>
        <td align="center">V</td>
        <td align="center">Input</td>
        <td align="left">The n x k reflector matrix, <strong>column-major</strong>, with the unit diagonal implicit<br>Only the FLOAT32 data type is supported</td>
    </tr>
    <tr>
        <td align="center">ldv</td>
        <td align="center">Input</td>
        <td align="left">The leading dimension of V, which must satisfy ldv >= max(1, n) and ldv <= INT32_MAX (INVALID_VALUE is returned when over the limit, preventing int32 truncation wraparound)</td>
    </tr>
    <tr>
        <td align="center">tau</td>
        <td align="center">Input</td>
        <td align="left">The k reflector scalars<br>Only the FLOAT32 data type is supported</td>
    </tr>
    <tr>
        <td align="center">T</td>
        <td align="center">Output</td>
        <td align="left">The k x k triangular factor, <strong>column-major</strong>; only the referenced triangle is written, and the other half is not touched</td>
    </tr>
    <tr>
        <td align="center">ldt</td>
        <td align="center">Input</td>
        <td align="left">The leading dimension of T, which must satisfy ldt >= max(1, k) and ldt <= INT32_MAX (INVALID_VALUE is returned when over the limit, preventing int32 truncation wraparound)</td>
    </tr>
    <tr>
        <td align="center">bufferOnDevice</td>
        <td align="center">Input</td>
        <td align="left">Device-side workspace, with no fewer than workspaceInBytesOnDevice bytes</td>
    </tr>
    <tr>
        <td align="center">workspaceInBytesOnDevice</td>
        <td align="center">Input/Output</td>
        <td align="left">An output for _bufferSize and an input for the main entry; the unit is <strong>bytes</strong> (different from the other four APIs, which count in elements)</td>
    </tr>
    <tr>
        <td align="center">bufferOnHost</td>
        <td align="center">Input</td>
        <td align="left">Host-side workspace buffer; not used by this implementation, and nullptr can be passed for the pointer</td>
    </tr>
    <tr>
        <td align="center">workspaceInBytesOnHost</td>
        <td align="center">Input/Output</td>
        <td align="left">An output pointer for _bufferSize, which must be non-null and is written as 0 bytes; an input value for the main entry, ignored by this implementation</td>
    </tr>
    </table>

- Operator constraints:
  - <strong>This API has no devInfo output</strong>: parameter errors are reported only through the return value (different from the other four APIs).
  - When n or k is 0, both workspace sizes are 0; the execution entry does not access V, tau, T, or the device workspace,
    these pointers can be nullptr, and the device workspace size can be passed as 0. The handle, enums, dimensions, leading dimensions, and data types are still validated.
  - _bufferSize does not read V, tau, or T, and passing nullptr is allowed.
  - The unreferenced half of T <strong>keeps its pre-invocation content</strong>, and the caller should not assume it is cleared.

- Invocation implementation
    Invokes the kernel function using the kernel invocation syntax <<<>>>.

## Return Values

Both entries return `aclsolverStatus_t`; this API **has no devInfo output**, and parameter errors are reported only through the return value. `_bufferSize` explicitly casts `(void)handle` (the size query is unrelated to handle/stream, xlarft_host.cpp:125), and the query can still succeed when the handle is null; both workspace size outputs must be non-null Host pointers. A null or Device output pointer causes `ACLSOLVER_STATUS_INVALID_VALUE` before either size is written.

| Return Value | Trigger Condition |
|---|---|
| `ACLSOLVER_STATUS_SUCCESS` | The query returns the workspace size or T generation has been submitted |
| `ACLSOLVER_STATUS_HANDLE_IS_NULLPTR` | Main entry only: the handle is nullptr |
| `ACLSOLVER_STATUS_INVALID_VALUE` | Invalid parameters (non-null params, invalid direct/storev values, n<0/k<0/n<k, insufficient ldv/ldt or exceeding INT32_MAX; the main entry additionally includes null bufferOnDevice or insufficient workspace); the main entry additionally includes a handle not bound to a stream |
| `ACLSOLVER_STATUS_NOT_SUPPORTED` | n > 4096 or k > 256 (same convention for both entries, with an early exit before size derivation; both entries return SUCCESS first for empty problems n==0 or k==0 when the other arguments are valid, so this value is not returned when k==0 and n>4096); any of dataTypeV/dataTypeTau/dataTypeT/computeType not being ACLSOLVER_R_32F (same convention for both entries, rejected by the parameter validation CheckArgs) |
| `ACLSOLVER_STATUS_INTERNAL_ERROR` | Main entry only: platform information acquisition fails, the AIC core count is 0, or it is insufficient to hold the rows of T |
| `ACLSOLVER_STATUS_EXECUTION_FAILED` | Main entry only: thread-level error after kernel dispatch |

## Invocation Example
- Complete code example: [aclsolverXlarft example](../../tests/xlarft/xlarft_test.cpp)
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

        // Construct the input data (V column-major, with the unit diagonal implicit)
        int64_t n = 8, k = 4;
        int64_t ldv = n, ldt = k;
        size_t wsDev = 0, wsHost = 0;
        aclsolverXlarft_bufferSize(handle, nullptr, ACLSOLVER_DIRECT_FORWARD, ACLSOLVER_STOREV_COLUMNWISE, n, k,
                                   ACLSOLVER_R_32F, nullptr, ldv, ACLSOLVER_R_32F, nullptr,
                                   ACLSOLVER_R_32F, nullptr, ldt, ACLSOLVER_R_32F, &wsDev, &wsHost);

        void *dV = nullptr, *dTau = nullptr, *dT = nullptr, *dWork = nullptr;
        aclrtMalloc(&dV, static_cast<size_t>(ldv) * k * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
        aclrtMalloc(&dTau, static_cast<size_t>(k) * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
        aclrtMalloc(&dT, static_cast<size_t>(ldt) * k * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
        if (wsDev > 0) {
            aclrtMalloc(&dWork, wsDev, ACL_MEM_MALLOC_HUGE_FIRST);
        }

        // Invoke aclsolverXlarft
        auto ret = aclsolverXlarft(handle, nullptr, ACLSOLVER_DIRECT_FORWARD, ACLSOLVER_STOREV_COLUMNWISE, n, k,
                                   ACLSOLVER_R_32F, dV, ldv, ACLSOLVER_R_32F, dTau,
                                   ACLSOLVER_R_32F, dT, ldt, ACLSOLVER_R_32F, dWork, wsDev, nullptr, 0);
        CHECK_RET(ret == ACLSOLVER_STATUS_SUCCESS, LOG_PRINT("aclsolverXlarft failed. ERROR: %d\n", ret); return ret);
        aclrtSynchronizeStream(stream);

        aclrtFree(dV); aclrtFree(dTau); aclrtFree(dT); if (dWork != nullptr) { aclrtFree(dWork); }


        // Release resources
        aclsolverDestroy(handle);
        aclrtDestroyStream(stream);
        aclrtResetDevice(deviceId);
        aclFinalize();

        return 0;
    }
    ```
