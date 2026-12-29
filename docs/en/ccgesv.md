# CCgesv

## Product Support

| Product | Supported |
| :--- | :---: |
| <term>Atlas 200I/500 A2 inference products</term> | × |
| <term>Atlas inference products</term> | × |
| <term>Atlas training products</term> | × |
| <term>Atlas A3 training products/Atlas A3 inference products</term> | × |
| <term>Atlas A2 training products/Atlas A2 inference products</term> | × |
| <term>Ascend 950PR/Ascend 950DT</term> | √ |

The device actually tested is Ascend 950PR. Atlas training products in the table refer to historical products of the pre-A2 generation.
Use the CANN Toolkit matched in the repository README. Other architectures keep the public APIs. A non-null handle
returns `ACLSOLVER_STATUS_ARCH_MISMATCH`, and a null handle returns `ACLSOLVER_STATUS_HANDLE_IS_NULLPTR`, without accessing inputs or outputs.

## Upstream and Downstream APIs

The LU factorization runs on a workspace copy of A. Both the factorization and the upper triangular back
substitution are device kernels of this interface itself; no other operator's implementation is used. See [Cgetrs](cgetrs.md) for solving with existing LU factors
(Cgetrs supports only Atlas A2/A3 while this interface is exclusive to Ascend 950, so the two cannot be combined on one
platform) and [CCgels](ccgels.md) for overdetermined least squares.

## Function Description

Solves the square linear system `A * X = B` with COMPLEX64 throughout, where A is `n × n` and B and X are `n × nrhs`.

- A workspace copy of A is factored with partial pivoting into `P * A = L * U`, and the pivot rows are written to dipiv.
- The first solution is `X = U \ (L \ (P * B))`. It is then refined in the same precision: the residual
  `R = B - A * X` is evaluated with error-compensated products and sums, `L * U * D = P * R` is solved and
  `X = X + D` is applied until `‖R‖∞ < √n · ‖X‖∞ · ‖A‖∞ · ε` or `R` is exactly zero, where ε is the single
  precision machine epsilon 2^-23 (`FLT_EPSILON`).
- dA stays unchanged when the refinement converges. If the residual still fails the criterion after 49 corrections, or when the residual
  becomes non-finite, dA is overwritten with L and U (the result then equals a single main-precision factorization and
  solve) and niter is negative; the interface then returns `ACLSOLVER_STATUS_IRS_OUT_OF_RANGE`.
- When a diagonal entry of U is exactly zero, dinfo reports its position, dX remains unchanged and the call returns
  `ACLSOLVER_STATUS_IRS_OUT_OF_RANGE` with `niter = -3`.

- Example \
    The input "dA" is the order-4 complex (real-part form) coefficient matrix $A_0$, the same matrix as in the [Cgetrs example](cgetrs.md):

    ```text
    [(4.0, 0.0), (3.0, 0.0), (2.0, 0.0), (1.0, 0.0)
     (3.0, 0.0), (4.0, 0.0), (3.0, 0.0), (2.0, 0.0)
     (2.0, 0.0), (3.0, 0.0), (4.0, 0.0), (3.0, 0.0)
     (1.0, 0.0), (2.0, 0.0), (3.0, 0.0), (4.0, 0.0)]
    ```

    The input "n" is: 4\
    The input "nrhs" is: 1\
    The input "dB" is:

    ```text
    [(10.0, 0.0)
     (8.0, 0.0)
     (8.0, 0.0)
     (10.0, 0.0)]
    ```

    After invoking the "aclsolverDnCCgesv" operator, \
    the output "dX" solves $A_0 X=B$ (the numbers satisfy the convergence condition above and can be checked with numpy):

    ```text
    [(3.0, 0.0)
     (-1.0, 0.0)
     (-1.0, 0.0)
     (3.0, 0.0)]
    ```

    The output "dipiv" holds the 1-based pivot rows of the factorization, the output "niter" is the
    number of residual assessments performed until convergence, which is at least 1, and the output "dinfo" is 0.

## Function Prototype

```c
aclsolverStatus_t aclsolverDnCCgesv_bufferSize(
    aclsolverHandle_t handle, int n, int nrhs,
    aclsolverFloatComplex *dA, int ldda, int *dipiv,
    aclsolverFloatComplex *dB, int lddb, aclsolverFloatComplex *dX, int lddx,
    void *dwork, size_t *lwork_bytes);

aclsolverStatus_t aclsolverDnCCgesv(
    aclsolverHandle_t handle, int n, int nrhs,
    aclsolverFloatComplex *dA, int ldda, int *dipiv,
    aclsolverFloatComplex *dB, int lddb, aclsolverFloatComplex *dX, int lddx,
    void *dWorkspace, size_t lwork_bytes, int *niter, int *dinfo);
```

## Parameter Description

| Parameter | Location | Description |
| --- | --- | --- |
| handle | Host | The created solver handle (the execution entry must first bind a non-null stream through `aclsolverSetStream`; otherwise `ACLSOLVER_STATUS_INVALID_VALUE` is returned. The query entry does not use the stream) |
| n, nrhs | Host scalar | `n >= 0`, `nrhs >= 0` |
| dA, ldda | Device input / Host scalar | Column-major `ldda × n`, `ldda >= max(1,n)`; overwritten with L and U when niter is -5 or -50, and unchanged otherwise |
| dipiv | Device output | n INT32 values; row i was interchanged with row `dipiv[i]` (1-based). Not written when `n = 0` or `nrhs = 0` |
| dB, lddb | Device read-only input / Host scalar | Column-major `lddb × nrhs`, `lddb >= max(1,n)`; the interface does not write to dB (see "Constraints and Status" for the exception when dA and dB overlap) |
| dX, lddx | Device output / Host scalar | Column-major `lddx × nrhs`, `lddx >= max(1,n)`; remains unchanged when `dinfo > 0` |
| dwork | Device parameter | bufferSize is a parameter reserved for API compatibility. NULL can be passed; it is not read or written |
| dWorkspace | Device workspace | Allocated with `aclrtMalloc` according to the query result; must not overlap dA, dipiv, dB, dX or dinfo |
| lwork_bytes | Host | An output size_t pointer for query; the number of bytes for computation, not the number of complex elements |
| niter | Host output | A writable int pointer. Positive: the number of residual assessments performed until convergence, at least 1; 1 means the first solution already satisfied the criterion and no correction was applied; a negative niter means the solve failed: `-3`: the factorization failed (here: a diagonal element of `U` is exactly zero, `dinfo > 0`); `-5`: an overflow occurred during the computation (here: a non-finite residual); `-50`: 49 corrections were applied and the 50th residual assessment still did not converge; 0 for an empty problem; also 0 when the input is rejected for non-finite values, and also the 0 written before the execution when the call stops with an execution error such as `ACLSOLVER_STATUS_EXECUTION_FAILED`; a call that fails the argument checks leaves niter unwritten. It cannot be nullptr or point into Device memory (otherwise `dinfo = -12` is written and `ACLSOLVER_STATUS_INVALID_VALUE` is returned; niter is the 12th non-handle parameter) |
| dinfo | Device output | Writable INT32; 0 indicates success, `-i` indicates an invalid parameter (numbering does not count handle), and a positive value i indicates that U(i,i) is exactly zero (1-based). It cannot be nullptr (if null, `ACLSOLVER_STATUS_INVALID_VALUE` is returned and no output is written) |

## Constraints and Status

- The type is `aclsolverFloatComplex` / COMPLEX64; only column-major order is supported, and broadcasting is not supported.
- `n` and `nrhs` only have to be non-negative and have no upper bound; the usable size is bounded by the available memory (the workspace grows with `n²` and with `n·nrhs`), and empty problems are handled.
- Allocate device memory for large problems with `ACL_MEM_MALLOC_HUGE_FIRST` or `ACL_MEM_MALLOC_HUGE_ONLY`. Device memory is split into a huge-page pool and a normal-page pool, and `ACL_MEM_MALLOC_NORMAL_ONLY` can only use the normal-page pool, which is much smaller than the total device memory. The interface needs about twice the size of the matrix in device memory (the matrix itself and its LU copy in the workspace), plus a right-hand-side workspace that grows with `n·nrhs` (three buffers for `y`, the residual and the correction, each `n·nrhs` complex values).
- A negative `n`, a negative `nrhs` or a leading dimension below the required value makes the execution and
  `bufferSize` entries share the same validation and return `ACLSOLVER_STATUS_INVALID_VALUE` (`dinfo = -1` for `n`, `dinfo = -2` for `nrhs`; numbering does not count handle).
- A zero dimension returns successfully: matrices are not accessed, dipiv is not written, Host niter=0 and Device dinfo=0 are
  written, and niter and dinfo must still be valid.
- During a `bufferSize` query, dA, dipiv, dB and dX do not participate in size derivation (neither their contents nor their
  addresses are read) and may be nullptr. The execution entry requires these buffers and dWorkspace to be non-null, to belong to
  the current Device and to meet the capacity and alignment of their footprints.
- dipiv, dX and dWorkspace must not overlap any other buffer, and dinfo must not overlap a data buffer. An overlap returns
  `ACLSOLVER_STATUS_INVALID_VALUE` and writes the negated argument number of the written buffer to dinfo (nothing is written
  when dinfo itself overlaps). dA and dB may overlap, but in that case a niter of -5 or -50 overwrites the part of dB that overlaps dA together with dA.
- `lwork_bytes` below the queried size writes `dinfo = -11`; a null dWorkspace writes `dinfo = -10`.
- A and B must be finite complex numbers. Otherwise `ACLSOLVER_STATUS_INVALID_VALUE` is returned with `dinfo = -3` and
  `dinfo = -6` respectively.
- The ldda and lddb padding, the content of dB and the dX padding remain unchanged; for the exception when dA and dB overlap, see the overlap rule above in this section.
- The main computation is completed on AI Core, and no CPU solving is invoked.

## Input Check and Synchronization Overhead

Before dispatching the main computation, the non-empty path scans every used element of A and B on the device for NaN/Inf,
then synchronizes the stream of the handle and copies the 4-byte check result to the Host so that
`ACLSOLVER_STATUS_INVALID_VALUE` can be returned synchronously. That synchronization also waits for tasks previously queued
on the same stream. In addition, every refinement iteration ends with one stream synchronization and an 8-byte readback that
decides convergence and supplies niter, so the invocation is not fully asynchronous. When it returns, the computation has
completed and dX, dipiv and dinfo can be read directly. Empty problems and argument rejections skip the input scan.

## Return Values

Both `aclsolverDnCCgesv` and `aclsolverDnCCgesv_bufferSize` return `aclsolverStatus_t`:

| Return | Meaning |
| --- | --- |
| `ACLSOLVER_STATUS_SUCCESS` | The invocation succeeds and the system was solved (including an empty problem); `niter` is then not negative |
| `ACLSOLVER_STATUS_IRS_OUT_OF_RANGE` | The solve failed, i.e. `niter` is -3, -5 or -50; `niter` and `dinfo` report the reason |
| `ACLSOLVER_STATUS_INVALID_VALUE` | Parameters other than handle, buffers, the workspace or the range are invalid, or an input is non-finite; the execution entry writes the corresponding negative `dinfo` value |
| `ACLSOLVER_STATUS_HANDLE_IS_NULLPTR` | The handle is null |
| `ACLSOLVER_STATUS_ARCH_MISMATCH` | Non-Ascend 950 platform |
| `ACLSOLVER_STATUS_EXECUTION_FAILED` | The input check or iteration status stream synchronization failed, or a kernel could not be enqueued |
| `ACLSOLVER_STATUS_MAPPING_ERROR` | Copying the input check result or the iteration status back to the Host failed |
| `ACLSOLVER_STATUS_INTERNAL_ERROR` | The AIV core count query failed, or querying the pointer attributes or the Device allocation range of an argument failed |
| handle/stream-related errors | Returned by the underlying handle or stream status |

## Invocation and Testing

Query `lwork_bytes` and allocate a Device workspace of the corresponding number of bytes; niter is allocated on the Host,
and dipiv, dinfo and dX on the Device. Read the results directly after the invocation. The example entry together with the
accuracy, padding, singular, unconverged L/U write-back, empty-problem and argument guard cases is [ccgesv_test.cpp](../../tests/ccgesv/ccgesv_test.cpp);
the declared smoke suite is [cases.json](../../tests/ccgesv/st/cases.json).
