# Cungqr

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

The input reflectors come from the [Cgeqrf factorization](cgeqrf.md); for applying Q, see [Cunmqr](cunmqr.md); for least squares, see [CCgels](ccgels.md); see [Sorgqr](sorgqr.md) for the real version.

## Function Description

Constructs the first `n` columns of the complete unitary matrix from the first k Householder reflectors produced by [Cgeqrf](cgeqrf.md), obtaining the explicit `m × n` matrix Q,
overwriting A in place. Requires `m >= n >= k >= 0`, and k less than n is supported. When `k=0`, the first n columns of the identity matrix are output.
The columns of Q satisfy `QᴴQ = I_n` (within floating-point error). Only when `m=n` is Q itself a unitary matrix.

- Example \
    The inputs "A" and "tau" are the outputs of the [Cgeqrf example](cgeqrf.md) for the matrix
    $A=\begin{bmatrix} 1+i & -0.8-3.6i \\ 1-i & 0.6+0.2i \end{bmatrix}$:

    ```
    [ -2.0+0.0i,  2.0+1.0i
      0.2-0.4i, -3.0+0.0i ]
    ```

    ```
    [ 1.5+0.5i, 2.0+0.0i ]
    ```

    The input "m" is: 2\
    The input "n" is: 2\
    The input "k" is: 2\
    After invoking the "aclsolverCungqr" operator, \
    the output "A" is the explicit unitary matrix Q (satisfying $Q^H Q=I$, consistent with the Q given by the [Cgeqrf example](cgeqrf.md)):

    ```
    [ -0.5-0.5i,  0.1+0.7i
      -0.5+0.5i, -0.7+0.1i ]
    ```

## Function Prototype

```c
aclsolverStatus_t aclsolverCungqr_bufferSize(
    aclsolverHandle_t handle, int m, int n, int k,
    const aclsolverFloatComplex *A, int lda, const aclsolverFloatComplex *tau, int *lwork);

aclsolverStatus_t aclsolverCungqr(
    aclsolverHandle_t handle, int m, int n, int k,
    aclsolverFloatComplex *A, int lda, const aclsolverFloatComplex *tau,
    aclsolverFloatComplex *work, int lwork, int *devInfo);
```

## Parameter Description

| Parameter | Location | Description |
| --- | --- | --- |
| handle | Host | The created solver handle; its stream is used |
| m, n, k | Host scalar | The number of rows and columns of Q and the number of reflectors used, `m >= n >= k >= 0` |
| A | Device input/output | Column-major `lda × n`; the lower triangle of the first k columns holds the reflectors, and the first n columns of Q are returned |
| lda | Host scalar | `lda >= max(1,m)`, not required to equal m; padding remains unchanged |
| tau | Device input | Length at least k; it can be empty when k=0, and computation does not modify tau |
| work | Device workspace | Allocated with `aclrtMalloc` according to the bufferSize result, and must not overlap with A or tau; `nullptr` can be passed when the query returns `lwork=0` |
| lwork | Host | An output pointer for query; the number of complex elements for computation, not the number of bytes |
| devInfo | Device output | One INT32; 0 for success, `-i` for an invalid parameter, not counting handle. It cannot be nullptr (if null, `ACLSOLVER_STATUS_INVALID_VALUE` is returned and no output is written; devInfo is the 9th non-handle parameter) |

## Constraints and Status

- The type is `aclsolverFloatComplex` / COMPLEX64; only column-major order and finite reflectors and tau are accepted.
  The reflector diagonal is an implicit 1, and the upper triangle does not participate in Q construction.
- The task guarantees all valid n, k within `1 <= m <= 4096`, and empty problems.
- When `n=0` (including `m=n=0`), matrices are not accessed and info=0 is written successfully; `m=0,n>0` returns a parameter error because `m >= n` is not satisfied. When non-empty and k=0, a writable A must still be provided.
- Invalid dimensions, lda, pointers, non-finite valid inputs, or an insufficient workspace return
  `ACLSOLVER_STATUS_INVALID_VALUE`; a null handle returns `ACLSOLVER_STATUS_HANDLE_IS_NULLPTR`.
- The lwork of bufferSize is on the Host; A, tau, work, and devInfo are all on the Device. During a query, A and tau do not participate in size derivation (neither their contents are read nor their addresses), and nullptr can be passed (two-phase usage can query the workspace size before allocating the data buffers); the execution entry's non-null checks on A and tau remain unchanged.
- The stream of the handle is reused. The input finiteness check requires synchronization to return the status; subsequent Q construction is executed on
  the same stream, and you must synchronize before reading or releasing outputs. CPU QR or Q construction is never invoked as a computation fallback.
- Repeated serial execution with the same input on the same stream uses a fixed computation order. A is the in-place output, and repeated tests must restore the input.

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

Both `aclsolverCungqr` and `aclsolverCungqr_bufferSize` return `aclsolverStatus_t`:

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

Keep the reflectors and tau output by geqrf, query the lwork this time and allocate the Device workspace, invoke the API, and check devInfo after synchronizing
the stream. If unmqr is to be invoked later, save the reflectors separately, because the explicit Q overwrites A.
You can run the `--operator cungqr` entry of [profile_case.cpp](../../tests/complex_qr/profile_case.cpp);
for complete precision, determinism, and performance commands, see the [Test Description](../../tests/complex_qr/README.md).
