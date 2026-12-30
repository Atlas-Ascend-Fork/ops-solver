# Spotrf

`aclsolverSpotrf` has two different API prototypes. When invoking, the parameter count, types, and memory conventions must be matched at the same time:

| API | Product | Parameters and Memory Conventions |
|:---|:---|:---|
| [Ascend 950 API](#ascend-950-api) | Ascend 950PR | `aclsolverFillMode_t`, 32-bit dimensions, 8 parameters, including the Device workspace; the matrix and info are on the Device, the matrix is column-major, and `aclsolverStatus_t` is returned |
| [A2/A3 API](#a2a3-api) | Atlas A2/A3 | `char uplo`, 64-bit `m,n`, 7 parameters, without workspace; follows the Host matrix input and the original invocation conventions, and `aclError` is returned |

The 950 API retains the C linkage symbols; the A2/A3 API retains the existing C++ linkage symbols.
C++ invocations select the corresponding overload by the complete prototype, and do not implicitly convert parameters or data layouts based on the device.
The implementations, parameter validation, return values, and storage conventions of the two APIs are as follows respectively.

## Upstream and Downstream APIs

The factorization result (L or U factors) can be directly used by [Spotrs solving](spotrs.md) and [Spotri inversion](spotri.md); see [Cpotrf](cpotrf.md) for the complex version.

## Ascend 950 API

### Product Support

| Product | Supported |
|:---|:---:|
| Atlas 200I/500 A2 inference products, Atlas inference products, Atlas training products | × |
| Atlas A2 training products/Atlas A2 inference products | × |
| Atlas A3 training products/Atlas A3 inference products | × |
| Ascend 950PR | √ |
| Ascend 950DT | √ |

### Function Description

`aclsolverSpotrf` performs Cholesky factorization on a single-precision real symmetric positive definite matrix (see [Cpotrf](cpotrf.md) for the complex version):

$$
A=L L^T\quad(\mathrm{LOWER}),\qquad A=U^T U\quad(\mathrm{UPPER}).
$$

Only the triangle specified by `uplo` is read and overwritten, and the other triangle and leading-dimension padding remain unchanged.
`aclsolverSpotrf_bufferSize` queries the workspace size the caller needs to provide.

### Function Prototype

```cpp
aclsolverStatus_t aclsolverSpotrf_bufferSize(
    aclsolverHandle_t handle, aclsolverFillMode_t uplo,
    int n, float *A, int lda, int *Lwork);

aclsolverStatus_t aclsolverSpotrf(
    aclsolverHandle_t handle, aclsolverFillMode_t uplo,
    int n, float *A, int lda, float *Workspace, int Lwork, int *devInfo);
```

### Parameter Description

| Parameter | Input/Output | Memory Location and Description |
|:---|:---:|:---|
| `handle` | Input | A handle created by `aclsolverCreate` and associated with the computation stream through `aclsolverSetStream` |
| `uplo` | Input | `ACLSOLVER_FILL_MODE_LOWER` or `ACLSOLVER_FILL_MODE_UPPER` |
| `n` | Input | The matrix order, `0 <= n <= 4096`; `ACLSOLVER_STATUS_INVALID_VALUE` is returned when over the limit |
| `A` | Input/output | Device FLOAT32, column-major; `A[i+j*lda]` is row i and column j, storing at least `lda*n` elements; the query API does not modify A |
| `lda` | Input | The number of float elements between the start addresses of two adjacent columns, `max(1,n) <= lda <= 16384`; exceeding the range returns `ACLSOLVER_STATUS_INVALID_VALUE` |
| `Lwork` (query) | Output | A Host `int*`, returning the required number of float elements |
| `Workspace` | Input | A Device FLOAT32 temporary buffer, with at least `Lwork` elements |
| `Lwork` (computation) | Input | The actually provided number of workspace elements, which cannot be passed in bytes |
| `devInfo` | Output | A Device `int*`, one status value; read after the stream is synchronized. <strong>It cannot be nullptr</strong> (if null, `ACLSOLVER_STATUS_INVALID_VALUE` is returned; devInfo is the 7th non-handle parameter) |

### Return Values

The API returns `aclsolverStatus_t`. For the specific values, see the [common conventions](cholesky.md#common-api-conventions).
`devInfo=0` of the computation API indicates the factorization succeeds; a positive value `k` indicates the first non-positive definite pivot position (starting from 1),
retaining the columns completed before it; a negative value indicates an invalid parameter, with the numbering starting from 1 per `uplo,n,A,lda,Workspace,Lwork,devInfo`,
and the first invalid parameter is reported when multiple parameters are invalid. A null handle is reported through the return value, without writing `devInfo`.
The query API has no `devInfo`, and parameter errors are reported only through the return value.

### Operator Constraints

- The input for valid computation must be a symmetric positive definite matrix, and only the FLOAT32 data type is supported.
- When `n=0`, the enum, `lda`, workspace parameters, and `devInfo` are still validated, `A=nullptr` is allowed, and the query returns 0.
- The workspace query does not access `A` and accepts `nullptr`, so it can run before `A` is allocated. The `Lwork` output pointer must be non-null.
- When `n<=64`, the required workspace is 0, and `Workspace=nullptr,Lwork=0` can be passed;
  other scales are allocated according to the query result. If a positive `Lwork` is actively passed in, `Workspace` cannot be null.
- The valid storage of A, workspace, and info must not overlap, and must remain valid until the computation stream completes.

### Invocation Example

For complete initialization, Device allocation, data transfer, and resource release, see
[`Run` in `cholesky_test.cpp`](../../tests/cholesky/cholesky_test.cpp).
The following snippet follows the `Check(int)` error checking function of the sample; `handle` has been associated with `stream`,
`dA` already holds the input, and `dInfo` has been allocated as a Device `int`.

```cpp
int lwork = 0;
Check(aclsolverSpotrf_bufferSize(handle, uplo, n, dA, lda, &lwork));
float *workspace = nullptr;
if (lwork > 0) {
    Check(aclrtMalloc(reinterpret_cast<void **>(&workspace),
                      size_t(lwork) * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST));
}
Check(aclsolverSpotrf(handle, uplo, n, dA, lda, workspace, lwork, dInfo));
Check(aclrtSynchronizeStream(stream));
int info = 0;
Check(aclrtMemcpy(&info, sizeof(info), dInfo, sizeof(info), ACL_MEMCPY_DEVICE_TO_HOST));
// When info == 0, the selected triangle of dA can continue to be passed to Spotrs or Spotri.
if (workspace) Check(aclrtFree(workspace));
```

### Build and Run

This API shares `src/cholesky/arch35/` and `tests/cholesky/` with the other Cholesky APIs.
Run in the root directory of the solver repository:

```bash
bash build.sh --soc=ascend950 --ops=cholesky --run
```

For the environment, offline dependencies, and the three-part test flow, see the [invocation sample description](../../tests/cholesky/README_en.md#compile-and-run).

## A2/A3 API

### Product Support

|Product             |  Supported  |
|:-------------------------|:----------:|
|  <term>Atlas 200I/500 A2 inference products</term>    |     ×    |
|  <term>Atlas inference products</term>    |     ×    |
|  <term>Atlas training products</term>    |     ×    |
|  <term>Atlas A3 training products/Atlas A3 inference products</term>   |     √    |
|  <term>Atlas A2 training products/Atlas A2 inference products</term>     |     √    |
|  <term>Ascend 950PR/Ascend 950DT</term>   |     ×    |


### Function Description

- API function\
    aclsolverSpotrf: performs Cholesky factorization on a real positive definite symmetric matrix.

- Computation formula
    $$
    A = L \cdot L^T
    $$
    where $A$ is a real positive definite symmetric matrix of order $n \times n$, $L$ is a lower triangular matrix, and $L^T$ is an upper triangular matrix.

    When `uplo='L'`, the factorization result $L$ is stored in the lower triangle of A; when `uplo='U'`, the factorization is per $A = U^T \cdot U$ ($U = L^T$ is an upper triangular matrix), and the factorization result $U$ is stored in the upper triangle of A.

- Example \
    The input "A" is:
    ```
    [1.000000 0.109793 -2.551319 -1.269791
     0.109793 81.012054 7.577830 12.328438
     -2.551319 7.577830 32.271538 3.670894
     -1.269791 12.328438 3.670894 103.555702]
    ```
    The input "n" is: 4\
    After invoking the "aclsolverSpotrf" operator, \
    when `uplo='U'`, the output "A" is the upper triangular matrix $U$ (that is, $L^T$):
    ```
    [1.000000 0.109793 -2.551319 -1.269791
     0.000000 9.000000 0.873105 1.385317
     0.000000 0.000000 5.000000 -0.155655
     0.000000 0.000000 0.000000 10.000000]
    ```
    When `uplo='L'`, the output "A" is the lower triangular matrix $L$:
    ```
    [1.000000 0.000000 0.000000 0.000000
     0.109793 9.000000 0.000000 0.000000
     -2.551319 0.873105 5.000000 0.000000
     -1.269791 1.385317 -0.155655 10.000000]
    ```


### Function Prototype
- Function definition
    ```
    aclError aclsolverSpotrf(
        aclsolverHandle_t handle,
        const char uplo,
        const int64_t m,
        const int64_t n,
        float *A,
        const int64_t lda,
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
        <td align="left">Solver handle, created through aclsolverCreate</td>
    </tr>
    <tr>
        <td align="center">uplo</td>
        <td align="center">Input</td>
        <td align="left">Specifies the triangle where the factorization result is stored: 'L' (A = LLᵀ, with the result L stored in the lower triangle of A) or 'U' (A = UᵀU, with the result U stored in the upper triangle of A); other values return ACL_ERROR_INVALID_PARAM</td>
    </tr>
    <tr>
        <td align="center">m</td>
        <td align="center">Input</td>
        <td align="left">Number of rows of matrix A, with the current constraint m == n (Cholesky requires a square matrix)</td>
    </tr>
    <tr>
        <td align="center">n</td>
        <td align="center">Input</td>
        <td align="left">Number of columns of matrix A, with the value range [1, 8192]</td>
    </tr>
    <tr>
        <td align="center">A</td>
        <td align="center">Input/Output</td>
        <td align="left">The input is matrix A; the output is the factorization result: when uplo='L', it is the lower triangular matrix L stored in the lower triangle of A, and when uplo='U', it is the upper triangular matrix U (that is, L^T) stored in the upper triangle of A<br>Only the FLOAT32 data type is supported, the ND data format is supported, and the shape is [n, n]</td>
    </tr>
    <tr>
        <td align="center">lda</td>
        <td align="center">Input</td>
        <td align="left">The memory address offset between left-right adjacent elements of A (the current constraint is lda >= n and lda <= 16384)</td>
    </tr>
    <tr>
        <td align="center">info</td>
        <td align="center">Reserved (must be non-null)</td>
        <td align="left">The current version requires a valid int32_t pointer, but it is not read or written, and does not provide the factorization status.</td>
    </tr>
    </table>

- Operator constraints:
  - m must equal n (Cholesky requires a square matrix); the value range of n is [1, 8192], and ACL_ERROR_INVALID_PARAM is returned when over the range.
  - lda >= n and lda <= 16384 (the kernel carries the row gap with a uint16_t byte count, and the number of columns of the 'U' factor members decreases round by round, so the worst row gap is determined by lda itself rather than lda - n).
  - info must be a valid pointer (not dereferenced in the current version, reserved for extension).
- Return value:
  - `ACL_SUCCESS`: the invocation succeeds, and the factorization result has been written back to `A`.
  - `ACL_ERROR_INVALID_PARAM`: `handle` is null or not bound to a stream; `m != n`, `uplo` is not `'U'`/`'L'`, `n` is not in `[1, 8192]`, `lda < n` or `lda > 16384`, or `A` or `info` is null.
  - `ACL_ERROR_RT_FEATURE_NOT_SUPPORT`: the device AI Core core count query is 0 (not supported by the current environment).
  - `ACL_ERROR_INTERNAL_ERROR`: the Host-side gather index table generation fails, or the GEMM dispatch table clearing fails.
  - Other non-zero values: passed through as their error codes when runtime calls such as device memory allocation, Host/Device data copy, kernel dispatch, or stream synchronization fail.

- Invocation implementation
    Invokes the kernel function using the kernel invocation syntax <<<>>>.

### Invocation Example
- Complete code example: [aclsolverSpotrf matrix Cholesky factorization example](../../tests/spotrf/spotrf_test.cpp)
- Core invocation steps:

    ```
    #include <cstdio>
    #include "acl/acl.h"
    #include "cann_ops_solver.h"

    int main()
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
        int64_t n = 4;
        size_t aMatrixFileSize = n * n * sizeof(float);
        float* A;
        aclrtMallocHost((void**)(&A), aMatrixFileSize);
        // Fill the A matrix data...

        const char uplo = 'L';
        int32_t infoVal = 0;
        int32_t *info = &infoVal;

        // Invoke aclsolverSpotrf
        auto ret = aclsolverSpotrf(handle, uplo, n, n, A, n, info);
        if (ret != ACL_SUCCESS) {
            std::fprintf(stderr, "aclsolverSpotrf failed. ERROR: %d\n", ret);
        }

        // Release resources
        aclrtFreeHost(A);
        aclsolverDestroy(handle);
        aclrtDestroyStream(stream);
        aclrtResetDevice(deviceId);
        aclFinalize();

        return ret;
    }
    ```
