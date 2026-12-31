# Cheevj

This page covers the Host-buffer API `aclsolverCheevj`. For the Ascend 950 (A5) Device API and its workspace query, see [aclsolverDnCheevj](dn_cheevj.md).

## Product Support

| Product | Supported |
|:---|:---:|
| Atlas 200I/500 A2 inference products | × |
| Atlas inference products | × |
| Atlas training products | × |
| Atlas A3 training products/Atlas A3 inference products | In development |
| Atlas A2 training products/Atlas A2 inference products | √ |
| Ascend 950PR/Ascend 950DT | × |

## Function Description

`aclsolverCheevj` computes the eigenvalues of a single-precision complex Hermitian matrix, with optional eigenvector computation:

$$
A V = V \Lambda
$$

where $A$ is an $n \times n$ complex Hermitian matrix, $\Lambda$ is the
diagonal matrix composed of real eigenvalues, and $V$ is the eigenvector matrix.

- `W` returns the $n$ single-precision real eigenvalues in ascending order.
- When `jobz=ACLSOLVER_EIG_MODE_VECTOR`, `A` returns the eigenvectors stored by column in place.
- When the numerical solving succeeds (`info=0`) and `jobz=ACLSOLVER_EIG_MODE_VECTOR`, the returned eigenvector
  matrix satisfies the orthonormality condition $V^H V=I$; the 2-norm of each column is 1, and the inner product between columns is 0.
- When `jobz=ACLSOLVER_EIG_MODE_NOVECTOR`, `A` remains unchanged.
- `uplo` specifies to read only the upper or lower triangle of `A`, and the other triangle does not participate in computation.
- `A` uses the column-major layout, and `lda` is the element span between the start positions of two adjacent columns.

## Function Prototype

```cpp
aclError aclsolverCheevj(
    aclsolverHandle_t handle,
    aclsolverEigMode_t jobz,
    aclsolverFillMode_t uplo,
    const int64_t n,
    std::complex<float> *A,
    const int64_t lda,
    float *W,
    int32_t *info);
```

## Parameter Description

| Parameter | Input/Output | Description |
|:---|:---:|:---|
| `handle` | Input | A solver handle created by `aclsolverCreate` and already bound to a **non-null** stream through `aclsolverSetStream` (required; `ACL_ERROR_INVALID_PARAM` is returned when the stream is not bound) |
| `jobz` | Input | Compute only the eigenvalues, or compute both the eigenvalues and eigenvectors; besides the enums `ACLSOLVER_EIG_MODE_NOVECTOR/VECTOR`, the characters `'N'`/`'V'` converted to enum values are also accepted |
| `uplo` | Input | Specifies to read the upper or lower triangle of `A`; besides the enums `ACLSOLVER_FILL_MODE_LOWER/UPPER`, the characters `'L'`/`'U'` converted to enum values are also accepted |
| `n` | Input | Non-negative matrix order; `n = 0` directly returns successfully and writes `info = 0` (without accessing `A`/`W`); the executable scale is determined by the available memory of the host and device |
| `A` | Input/Output | **Host memory** buffer: the API internally transfers it to the Device (or goes through the Host fallback by dispatch) for computation, and writes the eigenvectors back before returning; COMPLEX64, column-major; in vector mode, the eigenvectors are output in place |
| `lda` | Input | The leading dimension, satisfying `lda >= max(1, n)` |
| `W` | Output | **Host memory** output, FLOAT32 eigenvalues of length `n` in ascending order |
| `info` | Output | **Host memory** output: `0` indicates success; a negative value indicates an invalid parameter (`-2` jobz, `-3` uplo, `-4` n, `-5` A, `-6` lda, `-7` W); `-8` is a reserved marker for the kernel-side workspace not allocated; `-9` indicates the Host fallback exceeds the host memory budget, `-10` indicates Host allocation failure, and `-11` indicates other host-side exceptions; a positive value indicates the numerical solving is not complete |

## Return Values

The function returns `aclError` (different from the `aclsolverStatus_t` of the 950 C APIs in this repository):

- `ACL_SUCCESS`: the invocation completes (including the case where numerical failure is reported through a positive `info` value);
- `ACL_ERROR_INVALID_PARAM`: Host-side parameter validation fails (`info` is `-2` to `-7`, locating the parameter position; `handle` is counted in the 1-based numbering as the 1st parameter),
  the `handle` is null or not bound to a stream (in this case `info` is `0`: this value **does not represent success**, it is only written as 0 because parameter validation writes it first, and the return code prevails),
  or the Host fallback exceeds the host memory budget (`info = -9`, not a parameter position — for the budget upper limit, see "Numerical Computation Execution Path");
- `ACL_ERROR_INTERNAL_ERROR`: Host allocation failure (`info = -10`), other host-side exceptions (`info = -11`),
  or internal errors of device resource query/execution.

A successful return does not mean the eigendecomposition numerically succeeds: `info`, `W`, and the eigenvectors are all Host outputs, and stream synchronization and write-back have been completed before the API returns. The caller does not need to synchronize the stream again, and can directly read `info` after the return to determine the result. Conversely, `info = 0` also does not mean the invocation succeeds (for example, when the handle is not bound to a stream, `ACL_ERROR_INVALID_PARAM` is returned while `info` is 0), so both the return code and `info` must be checked when determining the result;
`-9` is not a parameter position number and should not be interpreted by the `-i` parameter locating rule.

Enum definitions:

```cpp
typedef enum {
    ACLSOLVER_EIG_MODE_NOVECTOR = 0,
    ACLSOLVER_EIG_MODE_VECTOR = 1
} aclsolverEigMode_t;

typedef enum {
    ACLSOLVER_FILL_MODE_LOWER = 0,
    ACLSOLVER_FILL_MODE_UPPER = 1
} aclsolverFillMode_t;
```

## Operator Constraints

- The input matrix must be a complex Hermitian matrix.
- Only COMPLEX64 input and FLOAT32 eigenvalue output are supported.
- The successful result of vector mode (`info=0`) returns an orthonormal eigenvector matrix; this condition applies to both
  `uplo=UPPER` and `uplo=LOWER`, and applies to different eigenvalues as well as repeated or numerically close eigenvalues.
- When `n=0`, `A` and `W` are allowed to be empty, and the API directly returns successfully.
- The API does not set a fixed upper limit on the matrix order; errors are returned when memory or device index resources are insufficient.
- After the invocation returns `ACL_SUCCESS`, you should still check whether `info` is `0`.

## Numerical Computation Execution Path

This API includes the AI Core kernel and Host CPU numerical computation branches, and not all inputs complete eigendecomposition on the AI Core.
The current implementation selects the path based on the matrix structure, order, and input magnitude: for example, diagonal matrices and 2×2 block diagonal matrices are handled by the Host;
some small-order, tridiagonal, or large-magnitude inputs go through Host Jacobi/Householder solving; fixed-shape or padding paths use
device kernels, and can fall back to Host solving after numerical checks. For the specific dispatch conditions, see
`CheevjDispatch` and its auxiliary functions in [`src/cheevj/arch22/cheevj_host.cpp`](../../src/cheevj/arch22/cheevj_host.cpp).

The Host numerical computation branch does not mean the complete public API can run without a device environment. The invocation must still satisfy the matched CANN/ACL environment,
handle, and memory constraints; the device path and the Host fallback after device execution may include ACL device memory transfer and synchronization.
The product support scope is still subject to "Product Support" on this page.

## Invocation Example

For the complete test entry, see
[`tests/cheevj/cheevj_test.cpp`](../../tests/cheevj/cheevj_test.cpp).

```cpp
#include <complex>
#include <vector>

#include "acl/acl.h"
#include "cann_ops_solver.h"

// The handle is created by aclsolverCreate, and a stream must have been bound through aclsolverSetStream (required: the API returns ACL_ERROR_INVALID_PARAM when the stream is not bound).
void RunCheevj(aclsolverHandle_t handle)
{
    int64_t n = 8;
    std::vector<std::complex<float>> a(n * n);
    std::vector<float> w(n);
    int32_t info = 0;

    // Fill the specified triangle of a in column-major order.
    aclError status = aclsolverCheevj(
        handle,
        ACLSOLVER_EIG_MODE_VECTOR,
        ACLSOLVER_FILL_MODE_LOWER,
        n,
        a.data(),
        n,
        w.data(),
        &info);
    if (status != ACL_SUCCESS || info != 0) {
        return;
    }
}
```

For build, contract test, complete correctness gate, and performance test commands, see
[`tests/cheevj/README_en.md`](../../tests/cheevj/README_en.md).
