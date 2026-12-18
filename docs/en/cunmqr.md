# Cunmqr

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

The input reflectors come from the [Cgeqrf factorization](cgeqrf.md); for constructing the explicit Q, see [Cungqr](cungqr.md); for least squares, see [CCgels](ccgels.md); see [Sormqr](sormqr.md) for the real version.

## Function Description

Applies the unitary transformation to matrix C using the Householder reflectors returned by [Cgeqrf](cgeqrf.md):

- LEFT: `C = op(Q) C`, with Q of order m.
- RIGHT: `C = C op(Q)`, with Q of order n.
- N: use Q; C: use the conjugate transpose Qᴴ. **T (ordinary transpose) is not supported and returns an error.**

Matrix C is updated in place; the input A and tau remain unchanged, and the caller does not need to construct the explicit Q in advance.

- Example \
    The inputs "A" and "tau" are the outputs of the [Cgeqrf example](cgeqrf.md) for the matrix
    $A=\begin{bmatrix} 1+i & -0.8-3.6i \\ 1-i & 0.6+0.2i \end{bmatrix}$ (the compact storage and tau are the same as in the [Cungqr example](cungqr.md)), \
    the input "C" is the original matrix A, the input "side" is: LEFT, the input "trans" is: C (conjugate transpose), the input "m" is: 2, the input "n" is: 2, and the input "k" is: 2.\
    After invoking the "aclsolverCunmqr" operator, \
    the output "C" is $Q^H C = Q^H A = R$ (that is, the upper triangular factor of the factorization, the right-hand side of $A=Q R$):

    ```
    [ -2.0+0.0i,  2.0+1.0i
       0.0+0.0i, -3.0+0.0i ]
    ```

    The values are element-by-element consistent with the upper triangle of the output A of the [Cgeqrf example](cgeqrf.md) (verifiable with numpy for $Q^H A$).

## Function Prototype

```c
aclsolverStatus_t aclsolverCunmqr_bufferSize(
    aclsolverHandle_t handle, aclsolverSideMode_t side, aclsolverOperation_t trans,
    int m, int n, int k, const aclsolverFloatComplex *A, int lda, const aclsolverFloatComplex *tau,
    const aclsolverFloatComplex *C, int ldc, int *lwork);

aclsolverStatus_t aclsolverCunmqr(
    aclsolverHandle_t handle, aclsolverSideMode_t side, aclsolverOperation_t trans,
    int m, int n, int k, const aclsolverFloatComplex *A, int lda, const aclsolverFloatComplex *tau,
    aclsolverFloatComplex *C, int ldc, aclsolverFloatComplex *work, int lwork, int *devInfo);
```

## Parameter Description

| Parameter | Location | Description |
| --- | --- | --- |
| handle | Host | The created solver handle |
| side | Host scalar | `ACLSOLVER_SIDE_LEFT=0` or `ACLSOLVER_SIDE_RIGHT=1` |
| trans | Host scalar | `ACLSOLVER_OP_N=0` or `ACLSOLVER_OP_C=2`; T=1 is invalid |
| m, n | Host scalar | The non-negative numbers of rows and columns of C |
| k | Host scalar | `0 <= k <= nq`, where nq is m for LEFT and n for RIGHT |
| A, lda | Device input / Host scalar | Column-major `lda × k` reflectors, `lda >= max(1,nq)` |
| tau | Device input | At least k complex coefficients |
| C, ldc | Device input/output / Host scalar | Column-major `ldc × n`, with the valid area `m × n`, `ldc >= max(1,m)` |
| work | Device workspace | The workspace required by the bufferSize query this time, and must not overlap with the input or output; `nullptr` can be passed when the query returns `lwork=0` |
| lwork | Host | An output pointer for query, and the number of complex elements for computation, not the number of bytes |
| devInfo | Device output | One INT32; 0 for success, `-i` for an invalid parameter, and numbering does not count handle. It cannot be nullptr (if null, `ACLSOLVER_STATUS_INVALID_VALUE` is returned and no output is written; devInfo is the 13th non-handle parameter) |

## Constraints and Status

- COMPLEX64, column-major order; broadcasting is not supported. lda and ldc can contain valid padding, and the padding of C remains unchanged.
- The task guarantees valid combinations of `m,n` from 1 to 4096, and empty problems; all four side/trans combinations are implemented.
- `m=0`, `n=0`, or `k=0` returns info=0 successfully without applying the transformation. Dimensions, enums, and leading dimensions
  must still be valid; empty problems allow null matrix pointers, and devInfo must be writable.
- Valid reflectors, tau, and C must be finite complex numbers. Invalid parameters or an insufficient workspace return
  `ACLSOLVER_STATUS_INVALID_VALUE`; if trans is rejected for being `ACLSOLVER_OP_T`, the execution entry sets writable `devInfo` to -2 (trans is the second argument excluding handle).
- A null handle returns `ACLSOLVER_STATUS_HANDLE_IS_NULLPTR`. bufferSize does not read Device data; during a query, A, tau, and C do not participate in size derivation (neither their contents are read nor their addresses), and nullptr can be passed (two-phase usage can query the workspace size before allocating the data buffers); the execution entry's non-null checks on A, tau, and C remain unchanged.
- The caller's stream is used; the input check requires synchronization to return the non-finite value error, and the subsequent transformation is executed on
  the same stream. Synchronize the stream before reading results or releasing memory.
- The core computation is completed by AI Core. Right multiplication handles the logical layout of Cᴴ in blocked packing and write-back,
  and the required buffers are already counted in the queried workspace, so the caller is not required to transpose.

## Input Check and Synchronization Overhead

Before dispatching the main computation, the non-null computation path first scans the actually used inputs on the device side to check NaN/Inf,
then synchronizes the stream corresponding to the handle, and copies the 4-byte check result to the Host, so as to synchronously return
`ACLSOLVER_STATUS_INVALID_VALUE`. This synchronization also waits for previously queued tasks on the same stream,
so the invocation is not fully asynchronous; the main computation is still dispatched on the same stream, and API return does not mean the main computation is complete.
Empty problem and parameter rejection paths do not perform this scan.

The scan adds read overhead related to the number of valid input elements; leading-dimension padding and the
implicit diagonal/upper triangle of reflectors are not valid inputs. For large matrices, evaluate both the proportion of the scan kernel and the full invocation duration.
Kernel performance statistics should include the check kernel; counting only the main computation underestimates the cost. Kernel duration does not include
the full overhead of Host waiting and D2H readback, so end-to-end latency cannot be claimed to be the same based on it.
Currently, no switch is provided to skip the check, so as to maintain the error return contract for non-finite inputs.

## Return Values

Both `aclsolverCunmqr` and `aclsolverCunmqr_bufferSize` return `aclsolverStatus_t`:

| Return | Meaning |
| --- | --- |
| `ACLSOLVER_STATUS_SUCCESS` | A successful workspace query writes `lwork` on the host. A successful execution call submits device operations to the stream. For an empty problem, it only enqueues writing `0` to `devInfo`. Synchronize the stream before reading device outputs. |
| `ACLSOLVER_STATUS_INVALID_VALUE` | Parameters other than handle, buffers, workspace, or range are invalid (including device-side non-finite input checks); the execution entry writes the corresponding negative `devInfo` value; a handle not bound to a stream also falls into this category |
| `ACLSOLVER_STATUS_HANDLE_IS_NULLPTR` | The handle is null |
| `ACLSOLVER_STATUS_ARCH_MISMATCH` | Non-Ascend 950 platform |
| `ACLSOLVER_STATUS_EXECUTION_FAILED` | Finiteness check stream synchronization, empty problem info dispatch, or main computation kernel enqueue fails |
| `ACLSOLVER_STATUS_MAPPING_ERROR` | Copying the 4-byte finiteness check status back to the Host (`aclrtMemcpy` D2H) fails |
| handle/stream-related errors | Returned by the underlying handle or stream status |

## Invocation and Testing

Pass in the reflectors and tau that have not yet been overwritten by ungqr, query and allocate work, and then invoke the API.
The example entry is `--operator cunmqr` of [profile_case.cpp](../../tests/complex_qr/profile_case.cpp).
The acceptance reference chain constructs the explicit Q with the same NPU reflectors; therefore verify through Cungqr first, and then check this API.
For complete commands, see the [Test Description](../../tests/complex_qr/README.md).
