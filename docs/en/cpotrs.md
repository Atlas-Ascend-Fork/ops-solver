# Cholesky Solving (COMPLEX64)

## Product Support

| Product | Support |
| --- | --- |
| <term>Ascend 950PR/Ascend 950DT</term> | √ |
| Other architectures | Not provided by this implementation |

## Upstream and Downstream APIs

The input factors come from the [Cpotrf factorization](cpotrf.md); for inversion, see [Cpotri](cpotri.md); see [Spotrs](spotrs.md) for the real version.

## Function Description

Takes the factorized triangular factors as the input, keeps A unchanged, and updates B to X in place. Cholesky factorization must be completed before the invocation; this API does not include the preceding factorization.

$$
A_0X=B,\quad A_0=LL^{H}\ \text{or}\ U^{H}U
$$

where $A_0$ is the original coefficient matrix, and the parameter `A` holds the corresponding Cholesky factor `L` or `U`.

- Example \
    The raw matrix $A_0$ is the same matrix as in the [Cgetrs example](cgetrs.md) (complex real-part form, Hermitian positive definite):
    ```
    [(4.0, 0.0), (3.0, 0.0), (2.0, 0.0), (1.0, 0.0)
     (3.0, 0.0), (4.0, 0.0), (3.0, 0.0), (2.0, 0.0)
     (2.0, 0.0), (3.0, 0.0), (4.0, 0.0), (3.0, 0.0)
     (1.0, 0.0), (2.0, 0.0), (3.0, 0.0), (4.0, 0.0)]
    ```

    The input "A" is the lower triangular factor L obtained from its Cpotrf factorization:
    ```
    [(2.0, 0.0), (0.0, 0.0),        (0.0, 0.0),         (0.0, 0.0)
     (1.5, 0.0), (1.32287566, 0.0), (0.0, 0.0),         (0.0, 0.0)
     (1.0, 0.0), (1.13389342, 0.0), (1.30930734, 0.0),  (0.0, 0.0)
     (0.5, 0.0), (0.94491118, 0.0), (1.09108945, 0.0),  (1.29099445, 0.0)]
    ```

    The input "uplo" is: ACLSOLVER_FILL_MODE_LOWER\
    The input "n" is: 4\
    The input "nrhs" is: 1\
    The input "B" is:
    ```
    [(10.0, 0.0)
     (8.0, 0.0)
     (8.0, 0.0)
     (10.0, 0.0)]
    ```

    After invoking the "aclsolverCpotrs" operator, \
    the output "B" is the solving result (the solution of $A_0 X=B$, consistent with the [Cgetrs example](cgetrs.md)):
    ```
    [(3.0, 0.0)
     (-1.0, 0.0)
     (-1.0, 0.0)
     (3.0, 0.0)]
    ```

    The preceding values satisfy $L L^{H}=A_0$ and $A_0 X=B$ (verifiable with numpy/scipy).

## Function Prototype

```cpp
#include "cann_ops_solver.h"

aclsolverStatus_t aclsolverCpotrs(aclsolverHandle_t handle, aclsolverFillMode_t uplo, int n, int nrhs,
    const aclsolverFloatComplex* A, int lda, aclsolverFloatComplex* B, int ldb, int* devInfo);

```

## Parameter Description

| Parameter | Direction and Location | Description |
| --- | --- | --- |
| handle | Input / host | Created by aclsolverCreate; uses the caller's stream bound to it. |
| uplo | Input / host | ACLSOLVER_FILL_MODE_LOWER or ACLSOLVER_FILL_MODE_UPPER; must be consistent with the Cholesky factorization invocation that generated the factors in `A`. |
| n | Input / host | int, the matrix order, 0≤n≤4096; `ACLSOLVER_STATUS_INVALID_VALUE` is returned when over the limit. |
| nrhs | Input / host | int, 0≤nrhs≤128; over-limit values return `ACLSOLVER_STATUS_INVALID_VALUE` and write `devInfo` = -3; n=0 or nrhs=0 is an empty problem. |
| A | Input / device | Column-major aclsolverFloatComplex factor matrix, with `L` or `U` stored in the selected triangle; each element consists of FP32 real and imag. All bytes remain unchanged during solving. |
| lda | Input / host | int, the distance between the start points of two adjacent columns of A, counted in complex elements, between max(1,n) and 16384 (inclusive); values outside this range return ACLSOLVER_STATUS_INVALID_VALUE; the padding area remains unchanged. |
| B | Input/output / device | The device matrix address of n×nrhs; column-major COMPLEX64, updated in place with the solution. |
| ldb | Input / host | int, the column stride of B, counted in complex elements, between max(1,n) and 16384 (inclusive); values outside this range return ACLSOLVER_STATUS_INVALID_VALUE; the padding area remains unchanged. |
| devInfo | Output / device | One int; asynchronously written, read after the invocation stream completes. |

## Constraints and Status

The matrix uses column-major order. LOWER uses L, and UPPER uses U; the unselected triangle does not participate in mathematical computation. The computation result is promised only for the selected triangle; the solving result X is a complete n×nrhs matrix (n×1 per matrix for the batched API), and is not trimmed by the selected triangle. The lda/ldb padding area remains unchanged.

Computation is executed asynchronously on the caller's stream; the query API does not start device tasks. The caller should wait for the stream to complete before reading the output, and destroy the handle first, then destroy the stream.

The return value uses aclsolverStatus_t, and the full set is in the [common conventions](cholesky.md#common-api-conventions). Success is ACLSOLVER_STATUS_SUCCESS; a null handle returns ACLSOLVER_STATUS_NOT_INITIALIZED (complex-family convention, different from the real-family HANDLE_IS_NULLPTR); a non-Ascend 950 build returns ACLSOLVER_STATUS_ARCH_MISMATCH; invalid parameters return ACLSOLVER_STATUS_INVALID_VALUE; a pointer attribute/range query failure in the Device range validation of info returns ACLSOLVER_STATUS_INTERNAL_ERROR (#670); a thread-level launch error returns ACLSOLVER_STATUS_EXECUTION_FAILED; and internal workspace allocation failure returns ACLSOLVER_STATUS_ALLOC_FAILED. Failure paths provide host ERROR logs. When allocation, initialization, or execution fails, info is undefined, and info=0 cannot be used to conclude success.

Check the host return status first; when SUCCESS is returned and the stream completes successfully, info=0 indicates success; for invalid parameters, when the handle, stream, and info are valid, a negative value is the 1-based position of the error parameter, not counting handle. During factorization, a positive value is the index of the earliest failing leading principal minor; during inversion, a positive value is the 1-based index of the first invalid diagonal element (non-positive real part, non-zero imaginary part, or non-finite real/imaginary part); solving reports only parameter errors.

A must be a valid Cholesky factor. Positive definiteness is verified by the preceding factorization, and the solving API does not perform the factorization again.

The internal workspace is reused by handle and stream, and expansion retains the old blocks until the handle is destroyed; its stream must remain alive until destruction completes.

When n or nrhs is zero, A and B may be null. Both lda and ldb must still be within [max(1,n), 16384] (values outside this range return ACLSOLVER_STATUS_INVALID_VALUE), and devInfo must be writable.

## Invocation Description

Native entry: [tests/cpotrs/cpotrs_test.cpp](../../tests/cpotrs/cpotrs_test.cpp). The complete invocation flow of the public C API is implemented by `InvokeFixture()` and `RunCase()` in the [shared runner](../../tests/utils/cholesky/fixture_runner.cpp), including workspace query, stream wait, and output reading.

### Invocation Example

`dFactor` must be the factor successfully generated by `aclsolverCpotrf`, and use the same `uplo`.
`dB` stores `n×nrhs` right-hand sides in column-major order, and `ldb` can differ from `lda`.

For example, for
$A_0=\begin{bmatrix}4&1\\1&3\end{bmatrix}$, the lower triangular factorization yields
$L=\begin{bmatrix}2&0\\0.5&\sqrt{11}/2\end{bmatrix}$.
When `uplo=ACLSOLVER_FILL_MODE_LOWER`, `n=2`, `nrhs=1`, `lda=2`, `ldb=3`,
and the valid column of B is `[5, 7]^T`, the valid column after solving is
$X=[8/11,23/11]^T$; the 3rd padding element of each column of B remains unchanged.

```cpp
Check(aclsolverCpotrs(handle, uplo, n, nrhs, dFactor, lda, dB, ldb, dInfo));
Check(aclrtSynchronizeStream(stream));
int info = -1;
Check(aclrtMemcpy(&info, sizeof(info), dInfo, sizeof(info), ACL_MEMCPY_DEVICE_TO_HOST));
```

After stream synchronization, `info==0` means `dB` holds the solution `X`, and `dFactor` remains unchanged.

```bash
bash build.sh --soc=ascend950 --ops=cpotrs --run
```

For the standard entry, CPU reference, padding, and deterministic verification, see the [Test Guide](../../tests/utils/cholesky/README_en.md). For the layout, lifecycle, and info constraints shared by all APIs, see the [Shared Description](cholesky.md).
