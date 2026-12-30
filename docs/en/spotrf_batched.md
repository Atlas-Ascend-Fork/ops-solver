# SpotrfBatched

## Product Support

| Product | Supported |
|:---|:---:|
| Atlas 200I/500 A2 inference products, Atlas inference products, Atlas training products | × |
| Atlas A2 training products/Atlas A2 inference products | × |
| Atlas A3 training products/Atlas A3 inference products | × |
| Ascend 950PR | √ |
| Ascend 950DT | √ |

## Function Description

`aclsolverSpotrfBatched` factorizes each single-precision real symmetric positive definite matrix in the Device pointer array:

$$
A_b=L_b L_b^T\ \text{or}\ A_b=U_b^T U_b,\qquad 0\le b<\mathrm{batchSize}.
$$

Matrices can be allocated separately, and non-contiguous slots are allowed; all matrices use the same `n`, `lda`, and `uplo`.
Each matrix overwrites the selected triangle in place, and returns an independent info.

- Example \
    The input "batchSize" is: 2, the input "n" is: 4, and the input "uplo" is: ACLSOLVER_FILL_MODE_LOWER. The two raw matrices are
    $A_0$ (the same matrix as in the [Sgetrf example](sgetrf.md)) and the diagonal matrix $A_1=\mathrm{diag}(2,4,8,16)$:
    ```
    A0 = [ 4.0, 3.0, 2.0, 1.0
           3.0, 4.0, 3.0, 2.0
           2.0, 3.0, 4.0, 3.0
           1.0, 2.0, 3.0, 4.0 ]
    ```
    ```
    A1 = [ 2.0, 0.0, 0.0, 0.0
           0.0, 4.0, 0.0, 0.0
           0.0, 0.0, 8.0, 0.0
           0.0, 0.0, 0.0, 16.0 ]
    ```

    After invoking the "aclsolverSpotrfBatched" operator, each slot outputs the lower triangular factor in place ($A_b=L_b L_b^T$, verifiable with numpy):
    ```
    L0 = [ 2.0,        0.0,        0.0,        0.0
           1.5,        1.32287566, 0.0,        0.0
           1.0,        1.13389342, 1.30930734, 0.0
           0.5,        0.94491118, 1.09108945, 1.29099445 ]
    ```
    ```
    L1 = [ 1.41421356, 0.0,        0.0,        0.0
           0.0,        2.0,        0.0,        0.0
           0.0,        0.0,        2.82842712, 0.0
           0.0,        0.0,        0.0,        4.0 ]
    ```

    Both slots of the output "infoArray" are: 0.

## Function Prototype

```cpp
aclsolverStatus_t aclsolverSpotrfBatched(
    aclsolverHandle_t handle, aclsolverFillMode_t uplo,
    int n, float *Aarray[], int lda, int *infoArray, int batchSize);
```

## Parameter Description

| Parameter | Input/Output | Memory Location and Description |
|:---|:---:|:---|
| `handle` | Input | A handle created by `aclsolverCreate` and associated with the computation stream |
| `uplo` | Input | Specifies the upper or lower triangle of each matrix to read and overwrite |
| `n` | Input | The matrix order, `0 <= n <= 4096` |
| `Aarray` | Input/output | A Device pointer array containing `batchSize` Device `float*` values; each matrix stores at least `lda*n` elements in column-major order; only the matrices are modified, and the pointer slots are not modified |
| `lda` | Input | The column stride of each matrix (number of float elements), `max(1,n) <= lda <= 16384`; exceeding the range returns `ACLSOLVER_STATUS_INVALID_VALUE` |
| `infoArray` | Output | A Device `int*` containing `batchSize` status values; it cannot be nullptr when `batchSize>0` (if null, `ACLSOLVER_STATUS_INVALID_VALUE` is returned; infoArray is the 5th non-handle parameter); it can be null and is not written when `batchSize=0` |
| `batchSize` | Input | A non-negative `int`, with the executable scale constrained by the actual memory resources; `batchSize < 0` returns `ACLSOLVER_STATUS_INVALID_VALUE` and writes the first slot of `infoArray` = -6 (the numbering does not count handle) |

## Return Values

For the API return values, see the [common conventions](cholesky.md#common-api-conventions).
`infoArray[b]=0` indicates the factorization of that matrix succeeds, and a positive value indicates the position of the first non-positive definite pivot of that matrix (starting from 1),
retaining the previously completed columns. When the Device detects `Aarray[b]=nullptr`, it writes only
`infoArray[b]` of that slot as `-3`, skips that matrix, and normally factorizes the other valid matrices.
In that case, the successful Host queuing still returns `ACLSOLVER_STATUS_SUCCESS`; you must check info item by item after synchronization.
Even if all matrix slots are null, this per-slot convention is not changed.

Host parameter errors return `ACLSOLVER_STATUS_INVALID_VALUE`; when writable slots exist,
all infoArray slots are written with the same negative number of the first invalid parameter when `batchSize>0`, numbered per
`uplo,n,Aarray,lda,infoArray,batchSize`. `batchSize=0` does not write info;
when batchSize is negative, the array length cannot be determined, and only the first slot is written when infoArray is non-null.
Among them, a null `Aarray` itself also corresponds to `-3`, so the Host parameter error and the
Device per-matrix error should be distinguished by combining the API return status, and cannot be judged only by the info value or the number of same-code slots.
Negative numbers are all defined by the parameter positions of each API; in `SpotrsBatched`, Aarray is the 4th parameter, hence `-4` is used.

## Operator Constraints

When `n > 0` and `batchSize > 0`, the Host copies the Device pointer arrays to Host memory and waits for the copies on the bound stream before checking matrix storage for overlap. This wait can also include earlier work queued on the same stream. Computation is still submitted asynchronously.

- Only FLOAT32 is supported; only the selected triangle is read and overwritten, and the other triangle and padding remain unchanged.
- The slots to be factorized must point to valid matrices, and the valid storage of the matrices must be independent of each other.
  Per-matrix Device errors cover null slots. The caller must ensure that each non-null address is accessible.
- `Aarray=nullptr` is allowed when `n=0` or `batchSize=0`, and the other parameters are still validated.
  When `batchSize>0`, infoArray must still be provided; `n=0` sets all info values to 0.
  When `batchSize=0`, infoArray can be null and info is not written.
- There is no public workspace parameter; internal buffers are managed by the handle. The wave partitioning upper limit of 4096 matrices is a scheduling strategy,
  not the batchSize upper limit of the API.
- The pointer array, matrices, and info must all remain valid until the associated computation stream completes.

## Invocation Example

For the complete pointer array allocation and Host-to-Device copy, see
[`cholesky_test.cpp`](../../tests/cholesky/cholesky_test.cpp).
The following follows the `Check(int)` of the sample; `dAarray` must be a Device pointer array, and a Host `float**` cannot be passed directly.
The array holds the Device addresses of each uploaded input; `dInfoArray` has `batchSize` Device `int` values.

```cpp
Check(aclsolverSpotrfBatched(handle, uplo, n, dAarray, lda, dInfoArray, batchSize));
Check(aclrtSynchronizeStream(stream));
std::vector<int> info(batchSize);
Check(aclrtMemcpy(info.data(), info.size() * sizeof(int), dInfoArray,
                  info.size() * sizeof(int), ACL_MEMCPY_DEVICE_TO_HOST));
// Check each info[b] separately; failed matrices do not affect the result checking of other matrices.
```

## Build and Run

Execute in the root directory of the solver repository where the [environment and dependency preparation](../../tests/cholesky/README_en.md#compile-and-run) has been completed:

```bash
bash build.sh --soc=ascend950 --ops=cholesky --run
```

The standard sample uses real Device pointer arrays, covering LOWER/UPPER and separate matrix allocation.
