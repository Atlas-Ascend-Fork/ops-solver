# Cholesky Inversion (COMPLEX64)

## Product Support

| Product | Support |
| --- | --- |
| <term>Ascend 950PR/Ascend 950DT</term> | √ |
| Other architectures | Not provided by this implementation |

## Upstream and Downstream APIs

The input factors come from the [Cpotrf factorization](cpotrf.md); for solving based on the factors, see [Cpotrs](cpotrs.md); see [Spotri](spotri.md) for the real version.

## Function Description

Takes the factorized triangular factors as the input, and generates the selected triangle of the inverse of the original matrix in place.

$$
A^{-1}=(LL^{H})^{-1}\quad\text{or}\quad (U^{H}U)^{-1}
$$

- Example \
    The raw matrix $A_0$ is the same matrix as in the [Cgetrs example](cgetrs.md) (complex real-part form, Hermitian positive definite), and its lower triangular factor L is the same as in the [Cpotrs example](cpotrs.md):
    ```
    [(2.0, 0.0), (0.0, 0.0),        (0.0, 0.0),         (0.0, 0.0)
     (1.5, 0.0), (1.32287566, 0.0), (0.0, 0.0),         (0.0, 0.0)
     (1.0, 0.0), (1.13389342, 0.0), (1.30930734, 0.0),  (0.0, 0.0)
     (0.5, 0.0), (0.94491118, 0.0), (1.09108945, 0.0),  (1.29099445, 0.0)]
    ```

    The input "uplo" is: ACLSOLVER_FILL_MODE_LOWER\
    The input "n" is: 4\
    After invoking the "aclsolverCpotri" operator, \
    the lower triangle of the output "A" is the lower triangle of $C=A_0^{-1}$ ($C=(L^{-1})^{H}L^{-1}$):
    ```
    [( 0.6, 0.0), ( 0.0, 0.0), ( 0.0, 0.0), ( 0.0, 0.0)
     (-0.5, 0.0), ( 1.0, 0.0), ( 0.0, 0.0), ( 0.0, 0.0)
     ( 0.0, 0.0), (-0.5, 0.0), ( 1.0, 0.0), ( 0.0, 0.0)
     ( 0.1, 0.0), ( 0.0, 0.0), (-0.5, 0.0), ( 0.6, 0.0)]
    ```

    The other-side triangle retains the original content per the API contract. When the complete complex inverse matrix is needed, copy only the output strict triangle conjugated to the other side, that is, $C_{ij}=\overline{C_{ji}}$, keeping the diagonal.
    For example, when LOWER returns $C_{21}=(-1+i)/4$, $C_{12}=(-1-i)/4$ should be filled in.
    The completed values of the preceding example are exactly consistent with the output of the [Sgetri example](sgetri.md) ($A_0 A_0^{-1}=I$, verifiable with numpy).

## Function Prototype

```cpp
#include "cann_ops_solver.h"

aclsolverStatus_t aclsolverCpotri_bufferSize(aclsolverHandle_t handle, aclsolverFillMode_t uplo, int n,
    aclsolverFloatComplex* A, int lda, int* Lwork);

aclsolverStatus_t aclsolverCpotri(aclsolverHandle_t handle, aclsolverFillMode_t uplo, int n, aclsolverFloatComplex* A,
    int lda, aclsolverFloatComplex* Workspace, int Lwork, int* devInfo);

```

## Parameter Description

| Parameter | Direction and Location | Description |
| --- | --- | --- |
| handle | Input / host | Created by aclsolverCreate; uses the caller's stream bound to it. |
| uplo | Input / host | ACLSOLVER_FILL_MODE_LOWER or ACLSOLVER_FILL_MODE_UPPER. |
| n | Input / host | int, the matrix order, 0≤n≤4096. |
| A | Input/output / device | Column-major aclsolverFloatComplex matrix, reading and writing the selected triangle; 8 bytes per element. |
| lda | Input / host | int, the distance between the start points of two adjacent columns of A, counted in complex elements, between max(1,n) and 16384 (inclusive); values outside this range return ACLSOLVER_STATUS_INVALID_VALUE; the padding area remains unchanged. |
| Workspace | Input / device | The workspace allocated by the caller; the actual number of elements is at least the Lwork returned by the query. |
| Lwork | Query output / host; computation input / host | int, the workspace size, counted in aclsolverFloatComplex elements; not the number of bytes. |
| devInfo | Output / device | One int; asynchronously written, read after the invocation stream completes. |

## Constraints and Status

The matrix uses column-major order. LOWER uses L, and UPPER uses U; the unselected triangle does not participate in mathematical computation. The computation result is promised only for the selected triangle, and the lda padding area remains unchanged. When completing the full inverse matrix, the other side should use the corresponding conjugate transpose values (Hermitian inverse), and the selected triangle must not be copied directly.

Computation is executed asynchronously on the caller's stream; the query API does not start device tasks. The caller should wait for the stream to complete before reading the output, and destroy the handle first, then destroy the stream.

The return value uses aclsolverStatus_t, and the full set is in the [common conventions](cholesky.md#common-api-conventions). Success is ACLSOLVER_STATUS_SUCCESS; a null handle returns ACLSOLVER_STATUS_NOT_INITIALIZED (complex-family convention, different from the real-family HANDLE_IS_NULLPTR); a non-Ascend 950 build returns ACLSOLVER_STATUS_ARCH_MISMATCH; invalid parameters return ACLSOLVER_STATUS_INVALID_VALUE; a pointer attribute/range query failure in the Device range validation of info returns ACLSOLVER_STATUS_INTERNAL_ERROR (#670); a thread-level launch error returns ACLSOLVER_STATUS_EXECUTION_FAILED; and internal workspace allocation failure returns ACLSOLVER_STATUS_ALLOC_FAILED. Failure paths provide host ERROR logs. When allocation, initialization, or execution fails, info is undefined, and info=0 cannot be used to conclude success.

Check the host return status first; when SUCCESS is returned and the stream completes successfully, info=0 indicates success; for invalid parameters, when the handle, stream, and info are valid, a negative value is the 1-based position of the error parameter, not counting handle. During factorization, a positive value is the index of the earliest failing leading principal minor; during inversion, a positive value is the 1-based index of the first invalid diagonal element (non-positive real part, non-zero imaginary part, or non-finite real/imaginary part); solving reports only parameter errors.

Empty scales allow the matrix address that needs no read to be null, but still require lda to be at least 1, and info to be writable.

The corresponding bufferSize query does not access `A` and accepts `nullptr`. Query before allocating `A`, then allocate `Lwork × sizeof(aclsolverFloatComplex)` bytes for the workspace. The query writes `Lwork` to a host output pointer, and computation uses a device workspace.

## Invocation Description

Native entry: [tests/cpotri/cpotri_test.cpp](../../tests/cpotri/cpotri_test.cpp). The complete invocation flow of the public C API is implemented by `InvokeFixture()` and `RunCase()` in the [shared runner](../../tests/utils/cholesky/fixture_runner.cpp), including workspace query, stream wait, and output reading.

```bash
bash build.sh --soc=ascend950 --ops=cpotri --run
```

For the standard entry, CPU reference, padding, and deterministic verification, see the [Test Guide](../../tests/utils/cholesky/README_en.md). For the layout, lifecycle, and info constraints shared by all APIs, see the [Shared Description](cholesky.md).
