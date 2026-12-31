# aclsolverDnCheevj

Ascend 950 (A5) builds export `aclsolverDnCheevj` and `aclsolverDnCheevj_bufferSize`. These interfaces follow [cuSOLVER Cheevj](https://docs.nvidia.com/cuda/cusolver/index.html#cusolverdn-t-syevj). Jacobi rotations solve $AQ=Q\operatorname{diag}(W)$ for an FP32 complex Hermitian matrix. The eigenvalues are real and $Q^H Q=I$. The legacy [aclsolverCheevj](cheevj.md) has a separate Host interface.

Use [aclsolverDnCheevjBatched](cheevj_batched.md) for multiple matrices of the same order. It submits work asynchronously and reports convergence per matrix.

## Signatures

See [cann_ops_solver.h](../../include/cann_ops_solver.h).

```c
aclsolverStatus_t aclsolverDnCheevj_bufferSize(
    aclsolverHandle_t handle, aclsolverEigMode_t jobz, aclsolverFillMode_t uplo,
    int n, const aclsolverFloatComplex* A, int lda, const float* W,
    int* lwork, aclsolverSyevjInfo_t params);

aclsolverStatus_t aclsolverDnCheevj(
    aclsolverHandle_t handle, aclsolverEigMode_t jobz, aclsolverFillMode_t uplo,
    int n, aclsolverFloatComplex* A, int lda, float* W,
    aclsolverFloatComplex* work, int lwork, int* info, aclsolverSyevjInfo_t params);
```

## Parameters and workspace

| Parameter | Location | Description |
| --- | --- | --- |
| `handle` | Host | Create with `aclsolverCreate`. Bind a non-null stream with `aclsolverSetStream` before solving. The workspace query needs no stream. |
| `jobz` | Host | `ACLSOLVER_EIG_MODE_NOVECTOR` requests eigenvalues alone. `ACLSOLVER_EIG_MODE_VECTOR` also requests eigenvectors. |
| `uplo` | Host | `ACLSOLVER_FILL_MODE_LOWER` selects the lower triangle. `ACLSOLVER_FILL_MODE_UPPER` selects the upper triangle. Only the real part of the diagonal is used. |
| `n`, `lda` | Host | Order `n >= 0` and column stride `lda >= max(1,n)` in complex elements. The workspace count must fit in an `int`. |
| `A` | Device | Column-major storage with `lda * n` elements of type `aclsolverFloatComplex`, each containing FP32 real and imaginary parts in that order. Supply finite values for all components used. On convergence, VECTOR returns the unit eigenvector for `W[j]` in column j. NOVECTOR leaves the matrix unspecified. Column padding is preserved. |
| `W` | Device | Array of `n` floats. The single-matrix solver always sorts in ascending order regardless of `sortEig`. |
| `lwork` | Host | Query output and solve input, in **aclsolverFloatComplex elements**. The query accepts NULL for `A` and `W` and leaves `*lwork` unchanged on error. |
| `work` | Device | Allocate at least `(size_t)lwork * sizeof(aclsolverFloatComplex)` bytes using the query result for the same arguments. |
| `info` | Device | One `int`. Copy it to the Host to check the result. |
| `params` | Host | Initialize the pointer to NULL and call [aclsolverDnCreateSyevjInfo](../api_list_en.md#jacobi-eigensolver-parameters). Serialize access to the object and release it with `aclsolverDnDestroySyevjInfo`. |

Use disjoint buffers on the current device for `A`, `W`, `work` and `info`. If `n = 0`, `lwork = 0` and the first three pointers may be NULL. Supply `info` and `params` even for an empty matrix, which returns zero for `info`, residual and sweeps.

## Convergence and status

Before the first rotation and after each full sweep, the solver checks $\|E\|_F \leq \mathrm{tol}\,\|A\|_F$ using the current off-diagonal part $E$ and the original matrix $A$. Supply a finite nonnegative tolerance. Zero selects the FP32 machine epsilon $2^{-23}$. The default limit is 100 sweeps. The solve synchronizes the bound stream. Then call `aclsolverDnXsyevjGetResidual` and `aclsolverDnXsyevjGetSweeps` for the absolute residual in the original units and the number of completed sweeps.

- On `ACLSOLVER_STATUS_SUCCESS`, `info = 0` indicates convergence. A value of `n + 1` signals nonconvergence or a result outside the finite FP32 range.
- Invalid arguments return `ACLSOLVER_STATUS_INVALID_VALUE`. The solve writes `-i` to a usable `info` for invalid argument i, counting from `jobz`. Invalid `lda`, insufficient `lwork` and invalid `params` give -5, -8 and -10 respectively.
- A null handle returns `ACLSOLVER_STATUS_HANDLE_IS_NULLPTR`. An unsupported architecture returns `ACLSOLVER_STATUS_ARCH_MISMATCH`. Launch, synchronization and result transfer failures return `ACLSOLVER_STATUS_EXECUTION_FAILED`. Failed calls preserve the previous query results.

## Example

Bind a stream, create `params` and allocate Device buffers for four complex numbers in `a`, two floats in `w` and one integer in `info`. Copy the column-major array `{{2,0}, {3,4}, {0,0}, {2,0}}` to `a`. The lower triangle gives eigenvalues -3 and 7.

```cpp
#include "cann_ops_solver.h"

bool Solve2(aclsolverHandle_t handle, aclsolverSyevjInfo_t params,
            aclsolverFloatComplex* a, float* w, int* info)
{
    constexpr auto mode = ACLSOLVER_EIG_MODE_VECTOR;
    constexpr auto uplo = ACLSOLVER_FILL_MODE_LOWER;
    int lwork = 0;
    if (aclsolverDnCheevj_bufferSize(handle, mode, uplo, 2, a, 2, w, &lwork, params)
        != ACLSOLVER_STATUS_SUCCESS) return false;

    void* work = nullptr;
    if (aclrtMalloc(&work, lwork * sizeof(aclsolverFloatComplex), ACL_MEM_MALLOC_HUGE_FIRST)
        != ACL_SUCCESS) return false;
    auto status = aclsolverDnCheevj(handle, mode, uplo, 2, a, 2, w,
                                   static_cast<aclsolverFloatComplex*>(work), lwork, info, params);
    aclrtFree(work);
    int result = -1;
    return status == ACLSOLVER_STATUS_SUCCESS &&
           aclrtMemcpy(&result, sizeof(result), info, sizeof(result), ACL_MEMCPY_DEVICE_TO_HOST)
               == ACL_SUCCESS && result == 0;
}
```

## Implementation and tests

The [kernel](../../src/cheevj/arch35/cheevj_kernel.cpp) solves nonempty matrices up to order 32 in the vector core's unified buffer. Larger matrices are padded to a multiple of 32. Vector cores compute local unitary rotations and [Cube](../../src/cheevj/arch35/cheevj_cube.h) updates $A_{ij}\leftarrow J_i^H A_{ij}J_j$ and optionally $Q_i\leftarrow Q_iJ_i$. All sweeps run in a single device task. Large orders or many sweeps may exceed the runtime's task timeout.

For each [CSV case](../../tests/cheevj/arch35/cheevj_test.csv), the [tests](../../tests/cheevj/arch35/cheevj_lapack_test.cpp) compare eigenvalues with double-precision LAPACK ZHEEV and check reconstruction, unitarity and agreement between modes. See the [test instructions](../../tests/cheevj/README_en.md).
