# CCgels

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

Internally implemented through [Cgeqrf factorization](cgeqrf.md) + [applying Q with Cunmqr](cunmqr.md) + back substitution; see [Sgels](sgels.md) for the real version.

## Function Description

Factorizes and solves `min ||A X - B||_F` with COMPLEX64 as the main precision, requiring `m >= n`.
A is `m × n`, B is `m × nrhs`, and X is `n × nrhs`. X is written to a separate output buffer, and B remains unchanged.
The valid area of A can be overwritten by the factorization result. The solution is obtained through QR, QᴴB, and upper triangular back substitution; direct solving returns niter=0.

- Example \
    The input "dA" is the order-4 complex (real-part form) coefficient matrix $A_0$, the same matrix as in the [Cgetrs example](cgetrs.md):
    ```
    [(4.0, 0.0), (3.0, 0.0), (2.0, 0.0), (1.0, 0.0)
     (3.0, 0.0), (4.0, 0.0), (3.0, 0.0), (2.0, 0.0)
     (2.0, 0.0), (3.0, 0.0), (4.0, 0.0), (3.0, 0.0)
     (1.0, 0.0), (2.0, 0.0), (3.0, 0.0), (4.0, 0.0)]
    ```

    The input "m" is: 4\
    The input "n" is: 4\
    The input "nrhs" is: 1\
    The input "dB" is:
    ```
    [(10.0, 0.0)
     (8.0, 0.0)
     (8.0, 0.0)
     (10.0, 0.0)]
    ```

    After invoking the "aclsolverCCgels" operator, \
    the output "dX" is the least squares solution (when $A_0$ is a square invertible matrix, it is consistent with the solution of the linear system $A_0 X=B$, the same as the [Cgetrs example](cgetrs.md)):
    ```
    [(3.0, 0.0)
     (-1.0, 0.0)
     (-1.0, 0.0)
     (3.0, 0.0)]
    ```

    The output "niter" is: 0 (direct solving path). The values satisfy $\min \|A_0X-B\|_F$ (verifiable with numpy).

## Function Prototype

```c
aclsolverStatus_t aclsolverCCgels_bufferSize(
    aclsolverHandle_t handle, int m, int n, int nrhs,
    aclsolverFloatComplex *dA, int ldda, aclsolverFloatComplex *dB, int lddb,
    aclsolverFloatComplex *dX, int lddx, void *dwork, size_t *lwork_bytes);

aclsolverStatus_t aclsolverCCgels(
    aclsolverHandle_t handle, int m, int n, int nrhs,
    aclsolverFloatComplex *dA, int ldda, aclsolverFloatComplex *dB, int lddb,
    aclsolverFloatComplex *dX, int lddx, void *dWorkspace, size_t lwork_bytes,
    int *niter, int *dinfo);
```

## Parameter Description

| Parameter | Location | Description |
| --- | --- | --- |
| handle | Host | The created solver handle (the execution entry must first bind a non-null stream through `aclsolverSetStream`; otherwise `ACLSOLVER_STATUS_INVALID_VALUE` is returned) |
| m, n, nrhs | Host scalar | `m >= n >= 0`, `nrhs >= 0` |
| dA, ldda | Device input/output / Host scalar | Column-major `ldda × n`, `ldda >= max(1,m)` |
| dB, lddb | Device read-only input / Host scalar | Column-major `lddb × nrhs`, `lddb >= max(1,m)`; remains unchanged after the invocation |
| dX, lddx | Device output / Host scalar | Separate column-major `lddx × nrhs`, `lddx >= max(1,n)` |
| dwork | Device parameter | bufferSize is a parameter reserved for API compatibility. NULL can be passed; it is not read or written |
| dWorkspace | Device workspace | Allocated with `aclrtMalloc` according to the query result, and must not overlap with A, B, or X |
| lwork_bytes | Host | An output size_t pointer for query; the number of bytes for computation, not the number of complex elements |
| niter | Host output | A writable int pointer. The current direct solving algorithm returns 0; it cannot be nullptr (if null, `dinfo = -12` is written and `ACLSOLVER_STATUS_INVALID_VALUE` is returned; niter is the 12th non-handle parameter) |
| dinfo | Device output | Writable INT32; 0 indicates success, `-i` indicates an invalid parameter (numbering does not count handle), and a positive value j indicates that the factorized R(j,j) is exactly zero (1-based). It cannot be nullptr (if null, `ACLSOLVER_STATUS_INVALID_VALUE` is returned and no output is written) |

## Constraints and Status

- The type is `aclsolverFloatComplex` / COMPLEX64; only column-major order is supported, and broadcasting is not supported.
- The task range is `1 <= n <= m <= 4096` and `1 <= nrhs <= 128`, and empty problems are handled. Range rejection applies only to valid problems where `m`, `n`, and `nrhs` are **all non-zero**: in that case, exceeding the range (`m`/`n` > 4096 or `nrhs` > 128) is not undefined behavior. The execution and `bufferSize` query entries share the same validation and deterministically return `ACLSOLVER_STATUS_INVALID_VALUE` (if `m`/`n` exceeds the limit, `dinfo = -1` is written; if `nrhs` exceeds the limit, `dinfo = -3` is written; numbering does not count handle). Empty problems with any dimension of 0 are not subject to this range, and short-circuit successful return per the empty problem item below (review response: aligned with the actual behavior of combinations such as `m=8192,n=0`, avoiding mutual exclusivity with the empty problem item).
- `m<n` is not supported and returns `ACLSOLVER_STATUS_INVALID_VALUE`. A should satisfy the full column rank solving condition.
- During a `bufferSize` query, dA, dB, and dX do not participate in size derivation (neither their contents are read nor their addresses), and nullptr can be passed (two-phase usage can query the workspace byte count before allocating the data buffers); the execution entry's non-null checks on dA, dB, dX and the dX independence (aliasing) check remain unchanged, and the `m`/`n`/`nrhs` range validation is shared by the query and execution entries.
- If an exactly zero diagonal exists after QR, the first position `dinfo=j>0` is returned per the reviewed design, back substitution is not executed, and X remains unchanged.
  The Host status still indicates whether the invocation was successfully dispatched; dinfo must be read after synchronization. This check does not infer numerical rank by tolerance,
  does not provide the minimum-norm solution for rank-deficient matrices, and does not misjudge a small but non-zero diagonal as zero.
- Parameters must first satisfy `m >= n >= 0`, `nrhs >= 0`, and a valid leading dimension.
  Under this premise, `n=0` (including `m=n=0`) or `nrhs=0` returns successfully; matrices are not accessed,
  Host niter=0 and Device dinfo=0 are written, and niter and dinfo must still be writable.
  `m=0,n>0` is the unsupported `m<n` case, returning `ACLSOLVER_STATUS_INVALID_VALUE` and dinfo=-1,
  and parameter validity checks are not skipped due to zero dimensions.
- A and B must be finite complex numbers. Invalid parameters, non-finite valid inputs, or an insufficient workspace return
  `ACLSOLVER_STATUS_INVALID_VALUE`; a null handle returns `ACLSOLVER_STATUS_HANDLE_IS_NULLPTR`.
- lda padding, all content of B, and X padding remain unchanged. The caller must provide separate A, B, and X buffers.
- The stream in the handle is used. The input finiteness check requires synchronization to return the status; subsequent computation is executed on
  the same stream, and you must synchronize before reading outputs or releasing the workspace.
- The main computation is completed on AI Core, and no CPU solving is invoked. HF32 block multiplication uses high-low bit compensation, and the precision is still verified through the full operator residual.

## Input Check and Synchronization Overhead

Before dispatching the main computation, the non-null computation path first scans the actually used inputs on the device side to check NaN/Inf,
then synchronizes the stream corresponding to the handle, and copies the 4-byte check result to the Host, so as to synchronously return
`ACLSOLVER_STATUS_INVALID_VALUE`. This synchronization also waits for previously queued tasks on the same stream,
so the invocation is not fully asynchronous; the main computation is still dispatched on the same stream, and API return does not mean the main computation is complete.
Empty problem and parameter rejection paths do not perform this scan.

The scan reads the entire `m × n` coefficient matrix A, including its diagonal and upper triangle,
and the entire `m × nrhs` right-hand side B. It skips leading-dimension padding.
For large matrices, evaluate both the proportion of the scan kernel and the full invocation duration.
Kernel performance statistics should include the check kernel; counting only the main computation underestimates the cost. Kernel duration does not include
the full overhead of Host waiting and D2H readback, so end-to-end latency cannot be claimed to be the same based on it.
Currently, no switch is provided to skip the check, so as to maintain the error return contract for non-finite inputs.

## Return Values

Both `aclsolverCCgels` and `aclsolverCCgels_bufferSize` return `aclsolverStatus_t`:

| Return | Meaning |
| --- | --- |
| `ACLSOLVER_STATUS_SUCCESS` | The invocation succeeds; whether the numerical factorization/back substitution succeeds is reported by `dinfo` |
| `ACLSOLVER_STATUS_INVALID_VALUE` | Parameters other than handle, buffers, workspace, or range are invalid; the execution entry writes the corresponding negative `dinfo` value |
| `ACLSOLVER_STATUS_HANDLE_IS_NULLPTR` | The handle is null |
| `ACLSOLVER_STATUS_ARCH_MISMATCH` | Non-Ascend 950 platform |
| `ACLSOLVER_STATUS_EXECUTION_FAILED` | Finiteness check stream synchronization, empty problem info dispatch, or main computation kernel enqueue fails |
| `ACLSOLVER_STATUS_MAPPING_ERROR` | Copying the 4-byte finiteness check status back to the Host (`aclrtMemcpy` D2H) fails |
| handle/stream-related errors | Returned by the underlying handle or stream status |

## Invocation and Testing

Query `lwork_bytes` and allocate a Device workspace of the corresponding number of bytes; niter is allocated on the Host, and dinfo is allocated on the
Device. After the invocation, synchronize the stream, and copy dinfo and X to the Host. Each repeated test must restore the modified A.
The example entry is `--operator cgels` in [profile_case.cpp](../../tests/complex_qr/profile_case.cpp);
for multi-RHS, padding, empty problem, error parameter, precision, and performance commands, see the [Test Description](../../tests/complex_qr/README.md).

Square matrices are judged by the maximum normalized residual of each RHS column; overdetermined matrices are judged by the normal equation optimality residual.
