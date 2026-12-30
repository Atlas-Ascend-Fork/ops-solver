# Cpotrf

Performs Cholesky factorization on a Hermitian positive definite complex matrix. Select the corresponding API by product. This page describes the parameters, constraints, and invocation examples of the A2/A3 C++ API and the Ascend950 C API respectively.

## Upstream and Downstream APIs

The factorization result (L or U factors) can be directly used by [Cpotrs solving](cpotrs.md) and [Cpotri inversion](cpotri.md); see [Spotrf](spotrf.md) for the real version.

(Note: the A2/A3 API on this page produces Host row-major factors, while Cpotrs/Cpotri are 950 Device column-major APIs — the storage convention must be converted for cross-platform use.)

## Product Support

| Product | Supported | Applicable API |
| --- | :---: | --- |
| <term>Atlas 200I/500 A2 inference products</term> | × | — |
| <term>Atlas inference products</term> | × | — |
| <term>Atlas training products</term> | × | — |
| <term>Atlas A3 training products/Atlas A3 inference products</term> | √ | A2/A3 C++ API |
| <term>Atlas A2 training products/Atlas A2 inference products</term> | √ | A2/A3 C++ API |
| <term>Ascend 950PR/Ascend 950DT</term> | √ | Ascend950 C API |

## API Selection

Both APIs are declared in `cann_ops_solver.h`, and the function names are both `aclsolverCpotrf`. The Ascend950 C API can also be invoked by C++ programs. Select the API by product and function prototype.

| Item | A2/A3 C++ API | Ascend950 C API |
| --- | --- | --- |
| Number of computation API parameters | 6 | 8 |
| uplo | Character `'L'` or `'U'` | `ACLSOLVER_FILL_MODE_LOWER` or `ACLSOLVER_FILL_MODE_UPPER` |
| Matrix A | Host row-major `std::complex<float>` | Device column-major `aclsolverFloatComplex` |
| Workspace | Allocated inside the API | Queried through `aclsolverCpotrf_bufferSize`, with the Device workspace allocated by the caller |
| info | Host pointer; written as 0 on successful return (does not detect non-positive definiteness), and not written on failure paths | Device pointer; asynchronously written on the invocation stream |
| Return type | `aclError` | `aclsolverStatus_t` |

Existing A2/A3 six-parameter invocations keep the original conventions. When migrating to Ascend950, prepare the input as a Device column-major matrix, query and allocate the workspace, invoke per the C API prototype below, and read the Device info after the stream completes. The addresses, layouts, parameters, and return values of the two APIs must not be mixed.

## A2/A3 C++ API: Host Row-Major Order

The function prototype, parameters, constraints, and invocation examples in this section apply to the A2/A3 products listed in the product table.

### Function Description

- API function\
  `aclsolverCpotrf`: performs Cholesky factorization on a Hermitian positive definite complex matrix (see [Spotrf](spotrf.md) for the real version).

- Computation formula

  When the input parameter `uplo` is `'L'`, the lower triangular Cholesky factor $L$ is computed:

  $$
  A=L\cdot L^{H}
  $$

  When the input parameter `uplo` is `'U'`, the upper triangular Cholesky factor $U$ is computed:

  $$
  A=U^{H}\cdot U
  $$

  where:

  - $A$ is a Hermitian positive definite complex matrix of order $n\times n$;
  - $L$ is a lower triangular matrix whose diagonal elements are positive real numbers;
  - $U$ is an upper triangular matrix whose diagonal elements are positive real numbers;
  - $L^{H}$ and $U^{H}$ denote the conjugate transpose of the matrices.

- Data storage description

  The input matrix `A` uses the `COMPLEX64` data type, and each element consists of one single-precision real part and one single-precision imaginary part.

  When `uplo` is `'L'`:

  - The input uses the lower triangular part of matrix `A`;
  - The lower triangular part of the output holds the Cholesky factor $L$;
  - The upper triangular part of the output is not a valid result and should not be used.

  When `uplo` is `'U'`:

  - The input uses the upper triangular part of matrix `A`;
  - The upper triangular part of the output holds the Cholesky factor $U$;
  - The lower triangular part of the output is not a valid result and should not be used.

- Example

  The input Hermitian positive definite matrix `A` is:

  ```
  [ 4+0i,   2-2i,   4+2i
    2+2i,  11+0i,  -2-3i
    4-2i,  -2+3i,  14+0i]
  ```

  The input `n` is:

  ```
  3
  ```

  When the input `uplo` is `'L'`, after invoking `aclsolverCpotrf`, the lower triangular part of matrix `A` holds matrix $L$:

  ```
  [ 2+0i,      *,      *
    1+1i,   3+0i,      *
    2-1i,  -1+2i,   2+0i]
  ```

  At this point:

  ```
  L =
  [ 2+0i,   0+0i,   0+0i
    1+1i,   3+0i,   0+0i
    2-1i,  -1+2i,   2+0i]
  ```

  and satisfies:

  $$
  A=L\cdot L^{H}
  $$

  When the input `uplo` is `'U'`, after invoking `aclsolverCpotrf`, the upper triangular part of matrix `A` holds matrix $U$:

  ```
  [ 2+0i,   1-1i,   2+1i
       *,   3+0i,  -1-2i
       *,      *,   2+0i]
  ```

  At this point:

  ```
  U =
  [2+0i,  1-1i,   2+1i
   0+0i,  3+0i,  -1-2i
   0+0i,  0+0i,   2+0i]
  ```

  and satisfies:

  $$
  A=U^{H}\cdot U
  $$

  The `*` in the preceding outputs indicates that the position does not belong to the valid output area, and its result is undefined.

### Function Prototype

- Function definition

  ```cpp
  aclError aclsolverCpotrf(
      aclsolverHandle_t handle,
      const char uplo,
      const int64_t n,
      std::complex<float> *A,
      const int64_t lda,
      int32_t *info);
  ```

- Parameter description

  <table>
  <tr>
      <td align="center">Parameter Name</td>
      <td align="center">Input/Output</td>
      <td align="center">Description</td>
  </tr>
  <tr>
      <td align="center">handle</td>
      <td align="center">Input</td>
      <td align="left">Solver handle, created through <code>aclsolverCreate</code>, and <strong>must</strong> have bound a non-null execution stream through <code>aclsolverSetStream</code> (if not bound, <code>ACL_ERROR_INVALID_PARAM</code> is returned, and it does not fall back to the default stream).</td>
  </tr>
  <tr>
      <td align="center">uplo</td>
      <td align="center">Input</td>
      <td align="left">
          Specifies whether the output is the upper or lower triangular part of matrix A.<br>
          Values:<br>
          <code>'L'</code>: output the lower triangular Cholesky factor L;<br>
          <code>'U'</code>: output the upper triangular Cholesky factor U.
      </td>
  </tr>
  <tr>
      <td align="center">n</td>
      <td align="center">Input</td>
      <td align="left">Order of matrix A. The shape of matrix A is [n, n].</td>
  </tr>
  <tr>
      <td align="center">A</td>
      <td align="center">Input/Output</td>
      <td align="left">
          The input is the Hermitian positive definite complex matrix A of order n×n, and the input triangle area used for factorization is specified by uplo.<br>
          When uplo is <code>'L'</code>, the lower triangular part of the output holds matrix L;<br>
          when uplo is <code>'U'</code>, the upper triangular part of the output holds matrix U.<br>
          Only the COMPLEX64 data type is supported, the ND data format is supported, and the logical shape is [n, n].<br>
          Each COMPLEX64 element consists of one float real part and one float imaginary part.
      </td>
  </tr>
  <tr>
      <td align="center">lda</td>
      <td align="center">Input</td>
      <td align="left">
          The element span (leading dimension) between the start addresses of two adjacent rows in matrix A, satisfying <code>lda &gt;= max(1, n)</code>.<br>
          The API internally converts the strided n×lda storage into a contiguous n×n matrix for computation.
      </td>
  </tr>
  <tr>
      <td align="center">info</td>
      <td align="center">Output</td>
      <td align="left">
          Factorization result information, with the int32_t data type.<br>
          Per POTRF semantics:<br>
          info=0 indicates the factorization succeeds;<br>
          info&gt;0 indicates the leading principal minor of the corresponding order is not a positive definite matrix, and the factorization is incomplete;<br>
          info&lt;0 indicates the parameter at the corresponding position is invalid.<br>
          The current implementation writes info=0 only on successful return. The two values info&gt;0 and info&lt;0 are not produced by the current implementation,
          that is, the non-positive definiteness of the input is not detected: a non-positive definite input also returns successfully with info=0, and the output is invalid in that case.
          Failure paths (invalid parameters, resource or execution failure) do not write info, keeping the pre-invocation content. On failure, the API return value prevails.
          A valid non-null pointer must still be passed in the invocation.
      </td>
  </tr>
  </table>

- Operator constraints

  - `uplo` supports only `'L'` and `'U'`.
  - The value range of `n` is `[1, 8192]`.
  - `lda` must be greater than or equal to `max(1, n)` and not exceed `16384`, in the unit of `COMPLEX64` elements.
  - The input matrix `A` must be a Hermitian positive definite complex matrix.
  - A Hermitian matrix satisfies:

    $$
    A=A^{H}
    $$

    that is:

    $$
    A_{i,j}=\overline{A_{j,i}}
    $$

  - The diagonal elements of matrix `A` should be real numbers, and their imaginary parts should be 0.
  - The data type of `A` supports only `COMPLEX64`, that is, `std::complex<float>`.
  - The current implementation writes `info=0` on successful return; failure paths (parameter validation, resource or dispatch failure) do not write `info` (keeping the pre-invocation content), and do not produce `info>0`/`info<0` — that is, the non-positive definiteness of the input is not detected: a non-positive definite input also returns successfully with `info=0`, the output is invalid in that case, and neither the return value nor `info` can reflect it. The caller must ensure the positive definiteness of the input by itself (see the next item). A valid non-null pointer must be provided in the invocation.
  - The current implementation recommends that the input be a complete Hermitian matrix, that is, both the upper and lower triangular areas of the matrix are initialized.
  - When `uplo` is `'L'`, only the lower triangular part of the output matrix `A` is valid.
  - When `uplo` is `'U'`, only the upper triangular part of the output matrix `A` is valid.
  - Do not read or rely on the data of the non-target triangle area in the output matrix.
  - If the input matrix is not a positive definite matrix, the output result is invalid.

- Invocation implementation

  Invokes the kernel function using the kernel invocation syntax `<<<>>>`.

### Invocation Example

- Complete code example: [aclsolverCpotrf complex matrix Cholesky factorization example](../../tests/cpotrf/cpotrf_test.cpp)

- Core invocation steps

    ```cpp
    #include <complex>
    #include <cstdint>
    #include "acl/acl.h"
    #include "cann_ops_solver.h"

    int32_t main(int32_t /*argc*/, char* /*argv*/[])
    {
        // Fixed usage. ACL initialization and resource application; any failing step goes uniformly to cleanup, releasing by completed steps in a centralized manner
        int32_t deviceId = 0;
        aclrtStream stream = nullptr;
        aclsolverHandle_t handle = nullptr;
        std::complex<float>* A = nullptr;
        int32_t infoVal = 0;
        int32_t *info = &infoVal;
        int64_t n = 4;
        size_t aMatrixFileSize = static_cast<size_t>(n) * n * sizeof(float) * 2;

        int32_t ret = aclInit(nullptr);
        if (ret != ACL_SUCCESS)
        {
            return ret;
        }
        ret = aclrtSetDevice(deviceId);
        if (ret != ACL_SUCCESS)
        {
            goto cleanup;
        }
        ret = aclrtCreateStream(&stream);
        if (ret != ACL_SUCCESS)
        {
            goto cleanup;
        }

        // Create the solver handle and set the stream
        ret = aclsolverCreate(&handle);
        if (ret != ACL_SUCCESS)
        {
            goto cleanup;
        }
        ret = aclsolverSetStream(handle, stream);
        if (ret != ACL_SUCCESS)
        {
            goto cleanup;
        }

        // Construct the input data
        ret = aclrtMallocHost((void **)(&A), aMatrixFileSize);
        if (ret != ACL_SUCCESS)
        {
            goto cleanup;
        }
        // Fill the A matrix data...

        // Invoke aclsolverCpotrf
        ret = aclsolverCpotrf(handle, 'U', n, A, n, info);
        if (ret != ACL_SUCCESS)
        {
            goto cleanup;
        }
        // Wait for the stream to complete before reading the output
        (void)aclrtSynchronizeStream(stream);

    // Centralized release: destroy the handle first, then destroy the stream
    cleanup:
        if (A != nullptr)
        {
            (void)aclrtFreeHost(A);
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
        return ret;
    }
    ```

## Ascend950 C API: Device Column-Major Order

The function prototype, parameters, constraints, and invocation description in this section apply to Ascend 950PR/Ascend 950DT, using the dav-3510 / arch35 implementation.

### Function Description

Reads the selected triangle of a Hermitian positive definite matrix, and generates L or U in place. For non-positive definiteness, returns the 1-based index of the earliest failing leading principal minor.

$$
A = LL^{H}\quad\text{or}\quad A = U^{H}U
$$

### Function Prototype

```cpp
#include "cann_ops_solver.h"

aclsolverStatus_t aclsolverCpotrf_bufferSize(aclsolverHandle_t handle, aclsolverFillMode_t uplo, int n,
    aclsolverFloatComplex* A, int lda, int* Lwork);

aclsolverStatus_t aclsolverCpotrf(aclsolverHandle_t handle, aclsolverFillMode_t uplo, int n, aclsolverFloatComplex* A,
    int lda, aclsolverFloatComplex* Workspace, int Lwork, int* devInfo);

```

### Parameter Description

| Parameter | Direction and Location | Description |
| --- | --- | --- |
| handle | Input / host | Created by aclsolverCreate; uses the caller's stream bound to it. |
| uplo | Input / host | ACLSOLVER_FILL_MODE_LOWER or ACLSOLVER_FILL_MODE_UPPER. |
| n | Input / host | int, the matrix order, 0≤n≤4096; `ACLSOLVER_STATUS_INVALID_VALUE` is returned when over the limit. |
| A | Input/output / device | Column-major aclsolverFloatComplex matrix, reading and writing the selected triangle; 8 bytes per element. |
| lda | Input / host | int, the distance between the start points of two adjacent columns of A, counted in complex elements, between max(1,n) and 16384 (inclusive); values outside this range return ACLSOLVER_STATUS_INVALID_VALUE; the padding area remains unchanged. |
| Workspace | Input / device | The workspace allocated by the caller; the actual number of elements is at least the Lwork returned by the query. |
| Lwork | Query output / host; computation input / host | int, the workspace size, counted in aclsolverFloatComplex elements; not the number of bytes. |
| devInfo | Output / device | One int; asynchronously written, read after the invocation stream completes. |

### Constraints and Status

The matrix uses column-major order. LOWER uses L, and UPPER uses U; the unselected triangle does not participate in mathematical computation. The computation result is promised only for the selected triangle, and the lda padding area remains unchanged.

Computation is executed asynchronously on the caller's stream; the query API does not start device tasks. The caller should wait for the stream to complete before reading the output, and destroy the handle first, then destroy the stream.

The return value uses aclsolverStatus_t, and the full set is in the [common conventions](cholesky.md#common-api-conventions). Success is ACLSOLVER_STATUS_SUCCESS; a null handle returns ACLSOLVER_STATUS_NOT_INITIALIZED (complex-family convention, different from the real-family HANDLE_IS_NULLPTR); a non-Ascend 950 build returns ACLSOLVER_STATUS_ARCH_MISMATCH; invalid parameters return ACLSOLVER_STATUS_INVALID_VALUE; a pointer attribute/range query failure in the Device range validation of info returns ACLSOLVER_STATUS_INTERNAL_ERROR (#670); a thread-level launch error returns ACLSOLVER_STATUS_EXECUTION_FAILED; and internal workspace allocation failure returns ACLSOLVER_STATUS_ALLOC_FAILED. Failure paths provide host ERROR logs. When allocation, initialization, or execution fails, info is undefined, and info=0 cannot be used to conclude success.

Check the host return status first; when SUCCESS is returned and the stream completes successfully, info=0 indicates success; for invalid parameters, when the handle, stream, and info are valid, a negative value is the 1-based position of the error parameter, not counting handle. During factorization, a positive value is the index of the earliest failing leading principal minor; during inversion, a positive value is the 1-based index of the first invalid diagonal element (non-positive real part, non-zero imaginary part, or non-finite real/imaginary part); solving reports only parameter errors.

Empty scales allow the matrix address that needs no read to be null, but still require lda to be at least 1, and info to be writable.

The corresponding bufferSize query does not access `A` and accepts `nullptr`. Query before allocating `A`, then allocate `Lwork × sizeof(aclsolverFloatComplex)` bytes for the workspace. The query writes `Lwork` to a host output pointer, and computation uses a device workspace.

The valid Device storage ranges of A, Workspace (with the actually provided Lwork elements), and devInfo must not overlap with each other; the corresponding buffers must remain valid until the caller's stream completes.

### Invocation Description

Native entry: [tests/cpotrf_950/cpotrf_950_test.cpp](../../tests/cpotrf_950/cpotrf_950_test.cpp). The complete invocation flow of the public C API is implemented by `InvokeFixture()` and `RunCase()` in the [shared runner](../../tests/utils/cholesky/fixture_runner.cpp), including workspace query, stream wait, and output reading.

```bash
bash build.sh --soc=ascend950 --ops=cpotrf_950 --run
```

For the standard entry, CPU reference, padding, and deterministic verification, see the [Test Guide](../../tests/utils/cholesky/README_en.md). For the layout, lifecycle, and info constraints shared by all APIs, see the [Shared Description](cholesky.md).
