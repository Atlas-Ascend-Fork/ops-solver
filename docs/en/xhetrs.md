# DnXhetrs

## Product Support

| **Product**                                             | **Supported** |
| :------------------------------------------------------ | :-----------: |
| Atlas 200I/500 A2 inference products                     |       ×       |
| Atlas inference products                                |       ×       |
| Atlas training products                                 |       ×       |
| Atlas A3 training products/Atlas A3 inference products   |       ×       |
| Atlas A2 training products/Atlas A2 inference products   |       ×       |
| Ascend 950PR/Ascend 950DT                               |       √       |

## Upstream and Downstream APIs

Supply nonsingular factors in aclsolverDnXhetrf format. Query [aclsolverDnXhetrs_bufferSize](xhetrs_buffer_size.md) and allocate the reported workspace sizes in bytes.

## Function Description

Solves $A X = B$ for a Hermitian indefinite matrix using its Bunch-Kaufman factors. Pass the factored matrix in `A`. The solution $X$ overwrites all `nrhs` columns of the `n`-row matrix `B`.

The lower form is $L D L^H$ and the upper form is $U D U^H$. The solver applies row swaps and triangular updates in factorization order, solves the one-by-one or two-by-two blocks of `D`, then substitutes back and undoes the swaps in reverse order. Back substitution uses the conjugate transpose. The imaginary part of each diagonal entry is ignored.

## Function Prototype

**Function definition**

```c
aclsolverStatus_t aclsolverDnXhetrs(
    aclsolverHandle_t handle,
    aclsolverParams_t params,
    aclsolverFillMode_t uplo,
    int64_t n,
    int64_t nrhs,
    aclsolverDataType_t dataTypeA,
    const void* A,
    int64_t lda,
    const int64_t* ipiv,
    aclsolverDataType_t dataTypeB,
    void* B,
    int64_t ldb,
    void* bufferOnDevice,
    size_t workspaceInBytesOnDevice,
    void* bufferOnHost,
    size_t workspaceInBytesOnHost,
    int* info);
```

See [cann_ops_solver.h](../../include/cann_ops_solver.h) for the declaration and [cann_ops_solver_common.h](../../include/cann_ops_solver_common.h) for the types.

**Parameter description**

| Parameter | Direction | Description |
| --- | --- | --- |
| `handle` | Input | Solver handle created by `aclsolverCreate`. |
| `params` | Input | Pass `nullptr` for the default settings or a live object created by [aclsolverDnCreateParams](create_params.md). |
| `uplo` | Input | `ACLSOLVER_FILL_MODE_LOWER` selects the lower triangle. `ACLSOLVER_FILL_MODE_UPPER` selects the upper triangle. |
| `n` | Input | Order of the coefficient matrix, `n >= 0`. |
| `nrhs` | Input | Number of right-hand sides, `nrhs >= 0`. |
| `dataTypeA` | Input | Element type of `A`. |
| `A` | Input | Read-only column-major Device factors with at least `lda * n` elements. Only the selected triangle is accessed. |
| `lda` | Input | Stride between consecutive columns in elements. Requires `lda >= max(1, n)`. |
| `ipiv` | Input | Read-only Device array of `n` indices of type `int64_t`. Use `nullptr` for unpivoted factors. |
| `dataTypeB` | Input | Element type of `B`. Must equal `dataTypeA`. |
| `B` | Input/output | Column-major Device matrix with at least `ldb * nrhs` elements. Column padding is preserved. |
| `ldb` | Input | Stride between consecutive columns in elements. Requires `ldb >= max(1, n)`. |
| `bufferOnDevice` | Input/output | Device workspace. Pass `nullptr` if the query returns zero bytes. |
| `workspaceInBytesOnDevice` | Input | Capacity of the Device workspace in bytes. Must cover the queried size. |
| `bufferOnHost` | Input/output | Host workspace. Pass `nullptr` if the query returns zero bytes. |
| `workspaceInBytesOnHost` | Input | Capacity of the Host workspace in bytes. Must cover the queried size. |
| `info` | Output | Pointer to one writable Device `int` for argument status. |

**Operator constraints**

| `dataTypeA` | Element layout | Bytes per element |
| --- | --- | --- |
| `ACLSOLVER_C_32F` | FP32 real part followed by FP32 imaginary part | 8 |
| `ACLSOLVER_C_64F` | FP64 real part followed by FP64 imaginary part | 16 |

If `n = 0` or `nrhs = 0`, matrix, pivot and workspace pointers may be null. A writable `info` is still required. Use disjoint buffers. Align matrices to the size of one real component, pivots and Host workspace to 8 bytes, and `info` to 4 bytes.

**Pivot indices**

Use the triangle and pivoting mode from factorization. Indices start at one. Unpivoted factors have only one-by-one blocks and require no row swaps.

| Pivot value | Block and interchange |
| --- | --- |
| `ipiv(i) = k > 0` | One-by-one block. Swap rows `i` and `k`. |
| Lower, `ipiv(i) = ipiv(i+1) = -k` | Two-by-two block. Swap rows `i+1` and `k`. |
| Upper, `ipiv(i-1) = ipiv(i) = -k` | Two-by-two block. Swap rows `i-1` and `k`. |

**Invocation implementation**

Bind a non-null stream using `aclsolverSetStream`. FP32 runs asynchronously on the AI Core. Synchronize the stream before reading results or freeing buffers.

FP64 synchronizes the stream first. For `n >= 32`, multiple Device cores pack the selected triangle of `A`. The solver copies the packed data into the Host workspace in one or more slices. The library uses up to 16 MiB of temporary Device memory. If stream synchronization fails after packing, the call reports an execution failure and leaves `B` unchanged. If synchronization also fails on retry, the library retains the buffer because the Device may still be using it. The workspace sizes returned by `aclsolverDnXhetrs_bufferSize` remain unchanged. If `n < 32`, a single column exceeds 16 MiB or allocation fails, the solver copies the selected triangle one column at a time.

The Host uses the remaining workspace to solve `B` in batches of up to 32 columns. For `ldb = n`, it reads and writes `B` one batch at a time. For `ldb > n`, it transfers only the first `n` elements of each column to preserve the padding. The Host selects serial execution or up to four threads for independent columns based on the matrix order, active column count in the current batch and available CPU cores. It reuses worker threads across batches within a single call.

## Return Values

| `aclsolverStatus_t` | Description |
| --- | --- |
| `ACLSOLVER_STATUS_SUCCESS` | The API call succeeded. |
| `ACLSOLVER_STATUS_HANDLE_IS_NULLPTR` | `handle` is null. |
| `ACLSOLVER_STATUS_INVALID_VALUE` | Unbound stream or invalid argument such as triangle, size, pointer or workspace. |
| `ACLSOLVER_STATUS_NOT_SUPPORTED` | Unsupported or mismatched matrix types. |
| `ACLSOLVER_STATUS_ARCH_MISMATCH` | Unsupported device. |
| `ACLSOLVER_STATUS_NOT_INITIALIZED` | The runtime has not been initialized. |
| `ACLSOLVER_STATUS_EXECUTION_FAILED` | Task execution, stream synchronization, or data transfer failed. |

Check the API status before reading `info`. Valid arguments produce zero. When the output is writable, `info = -i` identifies argument `i` counted after `handle`. The compute path checks pivot contents. Out-of-range or unpaired indices produce `-8` after successful submission and leave `B` unchanged. Check factorization success first. The solve does not detect singularity.

## Invocation Example

For a two-row complex FP32 system, `a`, `pivots`, `b` and `info` point to Device memory. With zeros on the diagonal of `D`, ones off the diagonal and `pivots = [-2, -2]`, the right-hand side `[3, 5]` becomes `[5, 3]` after synchronization.

```cpp
#include "cann_ops_solver.h"

aclsolverStatus_t SolveLower(aclsolverHandle_t handle, const void* a, const int64_t* pivots,
                             void* b, int* info)
{
    return aclsolverDnXhetrs(handle, nullptr, ACLSOLVER_FILL_MODE_LOWER, 2, 1, ACLSOLVER_C_32F,
                             a, 2, pivots, ACLSOLVER_C_32F, b, 2, nullptr, 0, nullptr, 0, info);
}
```
