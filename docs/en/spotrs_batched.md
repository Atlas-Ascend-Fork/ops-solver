# SpotrsBatched

## Product Support

| Product | Supported |
|:---|:---:|
| Atlas 200I/500 A2 inference products, Atlas inference products, Atlas training products | × |
| Atlas A2 training products/Atlas A2 inference products | × |
| Atlas A3 training products/Atlas A3 inference products | × |
| Ascend 950PR | √ |
| Ascend 950DT | √ |

## Function Description

`aclsolverSpotrsBatched` solves single-RHS linear systems using batched Cholesky factors:

$$
A_{0,b}x_b=b_b,\qquad A_{0,b}=L_b L_b^T\ \text{or}\ U_b^T U_b.
$$

The matrices in `Aarray` are the factors successfully factorized by APIs such as [SpotrfBatched](spotrf_batched.md), kept read-only;
the right-hand sides in `Barray` are overwritten with the solutions in place. Both the matrices and vectors can be allocated separately.

## Function Prototype

```cpp
aclsolverStatus_t aclsolverSpotrsBatched(
    aclsolverHandle_t handle, aclsolverFillMode_t uplo,
    int n, int nrhs, float *Aarray[], int lda,
    float *Barray[], int ldb, int *info, int batchSize);
```

## Parameter Description

| Parameter | Input/Output | Memory Location and Description |
|:---|:---:|:---|
| `handle` | Input | A handle created by `aclsolverCreate` and associated with the computation stream |
| `uplo` | Input | The triangle where each factor is located, and it must be consistent with the factorization |
| `n` | Input | The matrix order, `0 <= n <= 4096` |
| `nrhs` | Input | Valid computation supports only `nrhs=1` |
| `Aarray` | Input | A Device pointer array, where each Device FLOAT32 factor stores at least `lda*n` elements in column-major order |
| `lda` | Input | The column stride of the factors (number of float elements), `max(1,n) <= lda <= 16384`; exceeding the range returns `ACLSOLVER_STATUS_INVALID_VALUE` |
| `Barray` | Input/output | A Device pointer array, where each slot points to a Device buffer of at least `ldb` floats; the first n elements are overwritten from the RHS with the solution |
| `ldb` | Input | The column stride of the RHS (number of float elements), `max(1,n) <= ldb <= 16384`; exceeding the range returns `ACLSOLVER_STATUS_INVALID_VALUE` |
| `info` | Output | A non-null `int*`. A null pointer returns `ACLSOLVER_STATUS_INVALID_VALUE` (info is the 8th non-handle parameter). For `batchSize>0`, provide a Device buffer with at least `batchSize` slots. See "Return Values" for which slots are written. |
| `batchSize` | Input | A non-negative `int`, with the executable scale constrained by the actual memory resources |

## Return Values

For the API return values, see the [common conventions](cholesky.md#common-api-conventions).
When Host parameter validation fails and `batchSize>0`, the error number of the same first invalid parameter is written to all slots
(a negative value, numbered starting from 1 per `uplo,n,nrhs,Aarray,lda,Barray,ldb,info,batchSize`;
nothing is written when `batchSize=0`, and only the first slot is written when `batchSize<0`). The device-side pointer slot check traverses
all slots in parallel before computation, and a single thread writes the global result into the first slot: when any A slot is null, `info[0]=-4` is written; otherwise when any B slot
is null, `info[0]=-6` is written; when passing, `info[0]=0`. Slots other than the first slot are not written by this check and retain their pre-invocation values.
Matrix indices are not returned through info, and the caller must fix the pointer array as a whole and invoke again. The RHS is not modified at this point.
For a valid empty problem, `batchSize=0` leaves info unchanged. When `n=0` and `batchSize>0`, only `info[0]` is set to 0. All other slots retain their previous values.
This API does not re-judge factor positive definiteness or detect zero diagonals, and the infoArray of each factorization should be confirmed to be 0 one by one first.

## Operator Constraints

When `n > 0` and `batchSize > 0`, the Host copies the Device pointer arrays to Host memory and waits for the copies on the bound stream before checking matrix storage for overlap. This wait can also include earlier work queued on the same stream. Computation is still submitted asynchronously.

- Only FLOAT32 is supported, and valid computation (`n>0 && batchSize>0`) supports only a single RHS: in that case, `nrhs != 1` (including `nrhs=0`) returns `ACLSOLVER_STATUS_INVALID_VALUE` and writes all info slots = -3 (`nrhs` is the 3rd parameter, and the numbering does not count handle); `n` beyond `[0, 4096]` likewise returns `ACLSOLVER_STATUS_INVALID_VALUE` and writes all info slots = -2; `batchSize < 0` writes only the first info slot = -9.
- Empty problems (`n=0` or `batchSize=0`) allow non-negative nrhs and null Aarray/Barray;
  `max(1,n) <= lda/ldb <= 16384` must still be satisfied, and info must be non-null. See "Return Values" for the empty-problem behavior.
- Valid computation requires every pointer slot to be valid, the output vectors to be independent of each other, and no overlap with the factors, pointer array, or info.
  All storage of the factors remains unchanged, and the padding of the RHS remains unchanged.
  Aarray keeps the task-specified and cuSOLVER `float *Aarray[]` prototype; its read-only input semantics are guaranteed by the contract and tests.
- There is no workspace parameter, and no internal GM scratch is requested; the pointer array, factors, RHS, and info must all remain valid until the stream completes.

## Invocation Example

For the complete code, see [`cholesky_test.cpp`](../../tests/cholesky/cholesky_test.cpp).
The following follows the `Check(int)` of the sample; both `dAarray` and `dBarray` are Device pointer arrays,
and `dInfo` is a status array holding `batchSize` Device `int` values (the example below assumes `n > 0` and `batchSize > 0`). The factorization results of the factors should have been checked before the invocation.

```cpp
Check(aclsolverSpotrsBatched(handle, uplo, n, 1, dAarray, lda, dBarray, ldb, dInfo, batchSize));
Check(aclrtSynchronizeStream(stream));
int solveInfo = 0;
Check(aclrtMemcpy(&solveInfo, sizeof(solveInfo), dInfo, sizeof(solveInfo),
                  ACL_MEMCPY_DEVICE_TO_HOST));
// When solving succeeds and all factors are valid, solveInfo == 0, and each Barray slot holds the corresponding solution vector.
```

## Build and Run

Execute in the root directory of the solver repository where the [environment and dependency preparation](../../tests/cholesky/README_en.md#compile-and-run) has been completed:

```bash
bash build.sh --soc=ascend950 --ops=cholesky --run
```

The shared `cholesky_test` covers both triangle directions, real Device pointer arrays, and factor immutability.
