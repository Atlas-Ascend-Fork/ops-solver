# aclsolverDnCheevjBatched

Solve $A_k Q_k = Q_k \operatorname{diag}(W_k)$ for a batch of FP32 complex Hermitian matrices of the same order on Ascend 950 (A5). Each matrix has real eigenvalues and optional orthonormal eigenvectors. The implementation shares Jacobi rotations with [single-matrix Cheevj](dn_cheevj.md).

## Signatures

See [cann_ops_solver.h](../../include/cann_ops_solver.h).

```c
aclsolverStatus_t aclsolverDnCheevjBatched_bufferSize(
    aclsolverHandle_t handle, aclsolverEigMode_t jobz, aclsolverFillMode_t uplo,
    int n, const aclsolverFloatComplex* A, int lda, const float* W,
    int* lwork, aclsolverSyevjInfo_t params, int batchSize);

aclsolverStatus_t aclsolverDnCheevjBatched(
    aclsolverHandle_t handle, aclsolverEigMode_t jobz, aclsolverFillMode_t uplo,
    int n, aclsolverFloatComplex* A, int lda, float* W,
    aclsolverFloatComplex* work, int lwork, int* info,
    aclsolverSyevjInfo_t params, int batchSize);
```

## Arguments and storage

Supply `n >= 0`, `lda >= max(1, n)` and `batchSize >= 0`. Use the same dimensions and solver settings for each matrix. Indices below are zero-based. Promote factors to `size_t` before computing allocation sizes and offsets.

| Argument | Location | Description |
| --- | --- | --- |
| `handle` | Host | Create with `aclsolverCreate`. Bind a non-null stream with `aclsolverSetStream` before solving. Workspace queries do not require a bound stream. |
| `jobz` | Host | `ACLSOLVER_EIG_MODE_VECTOR` writes the eigenvectors into the columns of A on convergence. `ACLSOLVER_EIG_MODE_NOVECTOR` computes eigenvalues only and may overwrite A. |
| `uplo` | Host | `ACLSOLVER_FILL_MODE_UPPER` reads the upper triangle and `ACLSOLVER_FILL_MODE_LOWER` reads the lower triangle. Only the real diagonal is read. Supply finite values for all components read. |
| `A` | Device | Packed column-major array of `batchSize * lda * n` elements of type `aclsolverFloatComplex`. Entry (i,j) of matrix k is at `A[k*lda*n + j*lda + i]`. Column padding is preserved. |
| `W` | Device | Array of `batchSize * n` floats. The eigenvalue at `W[k*n + j]` corresponds to column j of matrix k. |
| `lwork` | Host | Total workspace in **aclsolverFloatComplex elements**. The query accepts NULL A and W and leaves the output unchanged on failure. |
| `work` | Device | Allocate at least `(size_t)lwork * sizeof(aclsolverFloatComplex)` bytes using the size queried with the same arguments. |
| `info` | Device | Array of `batchSize` integers with one status per matrix. |
| `params` | Host | Create and destroy with the [Jacobi parameter APIs](../api_list_en.md#jacobi-eigensolver-parameters). Serialize operations on the same object. |

A, W, work and info occupy disjoint regions on the current device. The packed matrix byte count must fit in `uint64_t`. Each nonempty solve launches one [device kernel](../../src/cheevj/arch35/cheevj_kernel.cpp).

- For `batchSize == 0`, `lwork = 0` and all four Device pointers may be NULL.
- For `n == 0` with a nonempty batch, `lwork = 0` and only info is required on the device. The solver zeros every entry on the bound stream.
- For `n == 1`, no workspace is needed. The eigenvalue is the real diagonal entry and VECTOR returns a unit vector.
- For orders 2 through 32, each vector core processes matrices independently in its unified buffer. Each matrix requires two complex workspace elements.
- For larger orders, groups of vector and Cube cores solve matrices in waves. Each matrix normally has its own workspace. If the total would exceed `INT_MAX` elements, the kernel reuses one wave of storage on the device. Query using the actual batch size on the target device.

## Ordering and status

The default is ascending eigenvalues within each matrix, with matching eigenvector columns. Call `aclsolverDnXsyevjSetSortEig(params, 0)` to keep the order after Jacobi sweeps. The convergence test, default tolerance and sweep limit match [single-matrix Cheevj](dn_cheevj.md).

**The solve is asynchronous.** After `ACLSOLVER_STATUS_SUCCESS`, synchronize the bound stream before reading or freeing buffers. A converged matrix has `info[k] == 0`. A matrix that fails to converge or produce finite FP32 results has `info[k] == n + 1`. Other matrices continue independently. After a successful submission, residual and sweep queries return `ACLSOLVER_STATUS_NOT_SUPPORTED` and leave their outputs unchanged, even for a batch of one. Workspace queries and validation failures preserve the previous result.

Invalid arguments return `ACLSOLVER_STATUS_INVALID_VALUE`. When safe to write, only `info[0]` receives the negative argument position counted from `jobz`. Insufficient workspace gives -8 and a negative batch size gives -11. See [single-matrix Cheevj](dn_cheevj.md) for null handle, architecture and launch errors.

## Example and tests

Assume a bound stream and default parameters. Allocate eight complex elements for A, four floats for W and two integers for info on the device. Pack two matrices of order 2 as `{{2,0},{3,4},{0,0},{2,0}, {5,0},{0,0},{0,0},{-2,0}}`. Reading the lower triangles gives `{-3,7,-2,5}` in W.

```cpp
#include "cann_ops_solver.h"

bool SolvePair(aclsolverHandle_t handle, aclsolverSyevjInfo_t params,
               aclsolverFloatComplex* a, float* w, int* info)
{
    constexpr auto mode = ACLSOLVER_EIG_MODE_VECTOR;
    constexpr auto lower = ACLSOLVER_FILL_MODE_LOWER;
    aclrtStream stream = nullptr;
    if (aclsolverGetStream(handle, &stream) != ACLSOLVER_STATUS_SUCCESS || !stream) return false;
    int size = 0;
    if (aclsolverDnCheevjBatched_bufferSize(handle, mode, lower, 2, a, 2, w, &size, params, 2)
        != ACLSOLVER_STATUS_SUCCESS) return false;
    void* work = nullptr;
    if (aclrtMalloc(&work, size * sizeof(aclsolverFloatComplex), ACL_MEM_MALLOC_HUGE_FIRST)
        != ACL_SUCCESS) return false;
    const auto status = aclsolverDnCheevjBatched(handle, mode, lower, 2, a, 2, w,
        static_cast<aclsolverFloatComplex*>(work), size, info, params, 2);
    const auto sync = aclrtSynchronizeStream(stream);
    aclrtFree(work);
    int result[2] = {-1, -1};
    return status == ACLSOLVER_STATUS_SUCCESS && sync == ACL_SUCCESS &&
           aclrtMemcpy(result, sizeof(result), info, sizeof(result), ACL_MEMCPY_DEVICE_TO_HOST)
               == ACL_SUCCESS && result[0] == 0 && result[1] == 0;
}
```

The [device tests](../../tests/cheevj_batched/cheevj_batched_test.cpp) run both output modes for each [batched CSV case](../../tests/cheevj_batched/cheevj_batched_test.csv). They compare each spectrum with LAPACK ZHEEV and check reconstruction and unitarity. Configure CANN, GoogleTest, LAPACK and BLAS, then run from the repository root.

```bash
python3 -m pytest -q tests/cheevj_batched/ut
NPU_DEVICE_ID=0 bash build.sh --soc=ascend950 --ops=cheevj_batched --run
```
