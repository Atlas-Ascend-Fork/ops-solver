# Ssyevj

## Scope

`aclsolverDnSsyevj` solves the real symmetric FP32 eigenproblem $A Q = Q \operatorname{diag}(W)$ using parallel Jacobi rotations. The [device implementation](../../src/syevj/README_en.md) uses SIMT for orders 1 to 32 and combines SIMT and Cube cores for blocked Jacobi sweeps on larger matrices. The argument order and stopping criterion follow [cuSOLVER syevj](https://docs.nvidia.com/cuda/cusolver/index.html#cusolverdn-t-syevj).

Only builds for Ascend 950 (A5) export `aclsolverDnSsyevj_bufferSize` and `aclsolverDnSsyevj`. All architectures support the [SyevjInfo parameter APIs](../api_list_en.md#jacobi-eigensolver-parameters).

## Prototypes

Both functions are declared in [cann_ops_solver.h](../../include/cann_ops_solver.h).

```c
aclsolverStatus_t aclsolverDnSsyevj_bufferSize(
    aclsolverHandle_t handle, aclsolverEigMode_t jobz, aclsolverFillMode_t uplo,
    int n, const float* A, int lda, const float* W, int* lwork, aclsolverSyevjInfo_t params);

aclsolverStatus_t aclsolverDnSsyevj(
    aclsolverHandle_t handle, aclsolverEigMode_t jobz, aclsolverFillMode_t uplo,
    int n, float* A, int lda, float* W, float* work, int lwork, int* info, aclsolverSyevjInfo_t params);
```

## Arguments

| Argument | Location | Description |
| --- | --- | --- |
| `handle` | Host | Create with `aclsolverCreate`. Bind a non-null stream with `aclsolverSetStream` before execution. The workspace query can run before binding. |
| `jobz` | Host | `ACLSOLVER_EIG_MODE_NOVECTOR` requests eigenvalues only. `ACLSOLVER_EIG_MODE_VECTOR` also requests eigenvectors. |
| `uplo` | Host | Read only the lower (`ACLSOLVER_FILL_MODE_LOWER`) or upper (`ACLSOLVER_FILL_MODE_UPPER`) triangle including the diagonal. |
| `n`, `lda` | Host | Order `n >= 0` and column stride `lda >= max(1,n)`. The workspace count must fit in an int. |
| `A` | Device | Column-major matrix of `lda * n` floats. Supply finite values in the selected triangle. On convergence, VECTOR returns the normalized eigenvector of `W[j]` in column j. NOVECTOR leaves the contents unspecified. Column padding is preserved. |
| `W` | Device | Array of `n` floats in ascending order, independent of `sortEig`. |
| `lwork` | Host | Query output and execution input in float elements. The query accepts NULL for `A` and `W` and preserves `*lwork` on failure. |
| `work` | Device | Allocate at least `(size_t)lwork * sizeof(float)` bytes using the query for the same `jobz`, `uplo`, `n` and `lda`. |
| `info` | Device | One int. Copy it to the Host and check it after execution. |
| `params` | Host | Initialize the pointer to NULL and create the [parameter object](../api_list_en.md#jacobi-eigensolver-parameters) with `aclsolverDnCreateSyevjInfo`. Serialize uses of each object and release it with `aclsolverDnDestroySyevjInfo`. |

`A`, `W`, `work` and `info` must be disjoint buffers on the current device. An empty problem requires zero workspace and accepts NULL for the first three buffers. It still requires `info` and `params` and records zero residual and zero sweeps.

For $1 \le n \le 32$, the current implementation needs only four `float` elements to record the result. For $n > 32$, let $m = 32\lceil n/32\rceil$. NOVECTOR requires $m^2 + 33m$ elements and VECTOR requires $2m^2 + 33m$. Both counts include $33m$ elements for diagonal corrections and block rotations. The solver handles padding internally. Pass the original `n` and `lda`. Call `aclsolverDnSsyevj_bufferSize` again after upgrading the library.

## Convergence and status

The solver checks $\|E\|_F \leq \mathrm{tol}\,\|A\|_F$ before the first rotation and after each complete sweep. $A$ is the original input matrix and $E$ is the current off-diagonal part. Use a finite, nonnegative relative tolerance. Zero selects FP32 machine precision $2^{-23}$. The default limit is 100 sweeps. The call synchronizes the bound stream. Afterwards, `aclsolverDnXsyevjGetResidual` and `aclsolverDnXsyevjGetSweeps` return the absolute residual in the original units and the number of completed sweeps.

For a blocked solve, one sweep covers all pairs of diagonal tiles in $m/16-1$ rounds. For example, the solver pads order 33 to 64 internally and counts three rounds as one sweep. If the input already meets the convergence criterion, the sweep count is zero.

All sweeps run in one device task. For large matrices or many sweeps, the total execution time may exceed the runtime's per-task timeout.

- On `ACLSOLVER_STATUS_SUCCESS`, inspect `info`. Zero indicates convergence. A value of `n+1` indicates nonconvergence or a result outside the finite representable range. Reaching the sweep limit still publishes the residual and sweep count.
- Invalid arguments return `ACLSOLVER_STATUS_INVALID_VALUE`. When `info` is usable, the solver writes `-i` for argument i, counting from `jobz`. An invalid `lda` gives -5, insufficient `lwork` gives -8, and invalid `params` gives -10.
- The solver returns `ACLSOLVER_STATUS_ARCH_MISMATCH` for an unsupported architecture or if the blocked solve lacks the required combination of one Cube core and two vector cores.
- A null handle returns `ACLSOLVER_STATUS_HANDLE_IS_NULLPTR`. An unbound stream returns `ACLSOLVER_STATUS_INVALID_VALUE` on execution. Launch, synchronization or transfer failures return `ACLSOLVER_STATUS_EXECUTION_FAILED`. Failed calls preserve the previous query results.

## Example

To solve $A=\begin{pmatrix}2&1\\1&2\end{pmatrix}$, bind a stream and create `params`. Allocate device buffers for four floats in `a`, two floats in `w`, and one integer in `info`. Copy `{2, 1, 0, 2}` into `a`. Selecting the lower triangle makes the solver ignore the third entry.

```cpp
#include "cann_ops_solver.h"

bool Solve2(aclsolverHandle_t handle, aclsolverSyevjInfo_t params, float* a, float* w, int* info)
{
    constexpr auto mode = ACLSOLVER_EIG_MODE_VECTOR;
    constexpr auto uplo = ACLSOLVER_FILL_MODE_LOWER;
    int lwork = 0;
    if (aclsolverDnSsyevj_bufferSize(handle, mode, uplo, 2, nullptr, 2, nullptr, &lwork, params)
        != ACLSOLVER_STATUS_SUCCESS) return false;

    void* work = nullptr;
    if (aclrtMalloc(&work, lwork * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) return false;
    auto status = aclsolverDnSsyevj(handle, mode, uplo, 2, a, 2, w, static_cast<float*>(work),
                                   lwork, info, params);
    aclrtFree(work);
    int result = -1;
    return status == ACLSOLVER_STATUS_SUCCESS &&
           aclrtMemcpy(&result, sizeof(result), info, sizeof(result), ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS &&
           result == 0;
}
```

On return of `true`, `w` contains `{1, 3}` and the two columns of `a` are the corresponding unit eigenvectors. Either sign is valid for each eigenvector. See the [test program](../../tests/syevj/syevj_lapack_test.cpp) for device and handle setup.

## Accuracy tests

The [CSV cases](../../src/syevj/README_en.md#test-cases) fill the unused triangle with NaNs to detect unintended reads. The tests promote the original matrix to double precision and call [LAPACK `DSYEV`](../../tests/common/framework/src/lapack_reference.cpp) for the reference spectrum. Let $D_V$, $D_N$, and $D_R$ be the diagonal matrices of VECTOR, NOVECTOR, and reference eigenvalues, respectively, and let $u=2^{-23}$.

The [accuracy checks](../../tests/common/framework/include/solver_test/eigen_checks.h) follow LAPACK [SDRVST](https://github.com/Reference-LAPACK/lapack/blob/master/TESTING/EIG/sdrvst.f) and compute the following ratios in double precision with safe minimum protection for the denominators. All four must be below the threshold of 60 from [sep.in](https://github.com/Reference-LAPACK/lapack/blob/master/TESTING/sep.in).

1. Reconstruction error $\|A-QD_VQ^T\|_1/(\|A\|_1 n u)$.
2. Orthogonality error $\|I-QQ^T\|_1/(n u)$.
3. Difference between modes $\|D_V-D_N\|_1/(\|D_V\|_1 u)$.
4. Difference from the reference eigenvalues $\|D_V-D_R\|_1/(\|D_V\|_1 u)$.

See [Running the tests](../../src/syevj/README_en.md#running-the-tests) for commands to run the full suite or just the regression for order 2049.
