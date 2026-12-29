# SsyevjBatched

## Scope

On Ascend 950, solve a batch of FP32 real symmetric eigenproblems $A_k Q_k = Q_k \operatorname{diag}(W_k)$ of the same order. Argument order, packed storage and per-matrix status follow [cuSOLVER syevjBatched](https://docs.nvidia.com/cuda/cusolver/index.html#cusolverdn-t-syevjbatched). The [implementation](../../src/syevj_batched/README_en.md) shares its Jacobi algorithm with [Ssyevj](syevj.md).

## Prototypes

Declared in [cann_ops_solver.h](../../include/cann_ops_solver.h).

```c
aclsolverStatus_t aclsolverDnSsyevjBatched_bufferSize(
    aclsolverHandle_t handle, aclsolverEigMode_t jobz, aclsolverFillMode_t uplo,
    int n, const float* A, int lda, const float* W, int* lwork,
    aclsolverSyevjInfo_t params, int batchSize);

aclsolverStatus_t aclsolverDnSsyevjBatched(
    aclsolverHandle_t handle, aclsolverEigMode_t jobz, aclsolverFillMode_t uplo,
    int n, float* A, int lda, float* W, float* work, int lwork, int* info,
    aclsolverSyevjInfo_t params, int batchSize);
```

## Arguments and storage

| Argument | Location | Description |
| --- | --- | --- |
| `handle` | Host | Create with `aclsolverCreate`. Use `aclsolverSetStream` to bind a non-null stream before computation. The workspace query requires no stream. |
| `jobz` | Host | `ACLSOLVER_EIG_MODE_NOVECTOR` computes eigenvalues only. `ACLSOLVER_EIG_MODE_VECTOR` also computes eigenvectors. |
| `uplo` | Host | `ACLSOLVER_FILL_MODE_LOWER` reads only the lower triangle. `ACLSOLVER_FILL_MODE_UPPER` reads only the upper triangle. Both include the diagonal. |
| `n`, `lda`, `batchSize` | Host | The matrix order and batch size must be nonnegative. The column stride must satisfy `lda >= max(1,n)`. |
| `A` | Device | Contiguous array of `lda * n * batchSize` floats. Element (i,j) of matrix k is at `A[k*lda*n + j*lda + i]` with zero-based indices. Supply finite values in the selected triangle. On convergence, VECTOR writes the corresponding unit eigenvector to column j. NOVECTOR leaves the matrix unspecified. Column padding is preserved. |
| `W` | Device | Contiguous array of `n * batchSize` floats. `W[k*n + j]` holds eigenvalue j of matrix k. |
| `lwork` | Host | Workspace size for the entire batch in float elements. The query accepts NULL for `A` and `W` and preserves `*lwork` on failure. |
| `work` | Device | Allocate `(size_t)lwork * sizeof(float)` bytes using the query result for the same arguments. |
| `info` | Device | Array of `batchSize` integers reporting the status of each matrix. |
| `params` | Host | Create the [Jacobi parameters](../api_list_en.md#jacobi-eigensolver-parameters) with `aclsolverDnCreateSyevjInfo`. Serialize uses of the same object. Release it with `aclsolverDnDestroySyevjInfo`. |

Use disjoint buffers on the current device for `A`, `W`, `work` and `info`. Promote factors to `size_t` before multiplying offsets and allocation sizes. The packed input byte count must fit in `uint64_t` and the workspace element count must fit in `int`.

For positive `n` and `batchSize`, the solver processes the entire batch in one kernel launch. The vector kernel uses four floats per matrix. The mixed kernel normally allocates separate workspace for every matrix. If the total would exceed `INT_MAX` float elements, the mixed kernel reuses one wave of workspace after device synchronization.

The selected kernel depends on the order, batch size, eigenvector option and available cores. A larger batch can require less workspace. After upgrading the library, query each configuration again on the target device and use the largest result when sharing a buffer across calls.

For `batchSize == 0`, the query returns zero and all four Device pointers may be NULL. For `n == 0` with a nonempty batch, the query also returns zero. The only required Device buffer is `info`, which the solver fills with zeros.

## Sorting, convergence and status

By default, the solver sorts each spectrum in ascending order and permutes the eigenvector columns accordingly. Call `aclsolverDnXsyevjSetSortEig(params, 0)` to keep the column order after the Jacobi sweeps. This preserves the grouping of eigenvalues when packing smaller problems into diagonal blocks. Pass a nonzero value to restore sorting.

Each matrix uses the [Ssyevj convergence criterion](syevj.md#convergence-and-status) independently. Defaults are FP32 machine precision and up to 100 sweeps. After a successful batched submission, even for one matrix, `aclsolverDnXsyevjGetResidual` and `aclsolverDnXsyevjGetSweeps` return `ACLSOLVER_STATUS_NOT_SUPPORTED` and preserve their outputs. Workspace queries and validation failures preserve the previous result.

- `ACLSOLVER_STATUS_SUCCESS` indicates successful submission. Synchronize the bound stream before reading results or releasing the buffers. `info[k] == 0` indicates convergence. A value of `n+1` indicates that matrix k did not converge or produce finite results. Other matrices are solved independently.
- Invalid arguments return `ACLSOLVER_STATUS_INVALID_VALUE`. When safe to write, `info[0]` receives `-i` for invalid argument i, counting from `jobz`. Insufficient `lwork` gives -8 and a negative `batchSize` gives -11.
- A null handle returns `ACLSOLVER_STATUS_HANDLE_IS_NULLPTR`. Computation without a bound stream returns `ACLSOLVER_STATUS_INVALID_VALUE`. An unsupported device returns `ACLSOLVER_STATUS_ARCH_MISMATCH`. A launch failure returns `ACLSOLVER_STATUS_EXECUTION_FAILED`.

## Example

Use default parameters and a handle with a bound stream. Allocate 8 floats for `a`, 4 floats for `w` and 2 integers for `info` on the device. Copy the packed lower triangles `{2, 1, 0, 2, 5, 0, 0, -2}` to `a`.

```cpp
#include "cann_ops_solver.h"

bool SolvePair(aclsolverHandle_t handle, aclsolverSyevjInfo_t params, float* a, float* w, int* info)
{
    constexpr auto mode = ACLSOLVER_EIG_MODE_VECTOR;
    constexpr auto lower = ACLSOLVER_FILL_MODE_LOWER;
    aclrtStream stream = nullptr;
    if (aclsolverGetStream(handle, &stream) != ACLSOLVER_STATUS_SUCCESS || !stream) return false;
    int lwork = 0;
    if (aclsolverDnSsyevjBatched_bufferSize(handle, mode, lower, 2, a, 2, w, &lwork, params, 2)
        != ACLSOLVER_STATUS_SUCCESS) return false;

    void* work = nullptr;
    if (aclrtMalloc(&work, lwork * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) return false;
    auto status = aclsolverDnSsyevjBatched(handle, mode, lower, 2, a, 2, w, static_cast<float*>(work),
                                          lwork, info, params, 2);
    auto sync = aclrtSynchronizeStream(stream);
    aclrtFree(work);
    int result[2] = {-1, -1};
    return status == ACLSOLVER_STATUS_SUCCESS && sync == ACL_SUCCESS &&
           aclrtMemcpy(result, sizeof(result), info, sizeof(result), ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS &&
           result[0] == 0 && result[1] == 0;
}
```

On success, `w` contains `{1, 3, -2, 5}`. Each group of four elements in `a` holds the orthonormal eigenvectors of one matrix. See the [test program](../../tests/syevj_batched/syevj_batched_test.cpp) for device setup and accuracy checks.
