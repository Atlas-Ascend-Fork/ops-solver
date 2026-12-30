# Spotrs

## Product Support

| Product | Supported |
|:---|:---:|
| Atlas 200I/500 A2 inference products, Atlas inference products, Atlas training products | × |
| Atlas A2 training products/Atlas A2 inference products | × |
| Atlas A3 training products/Atlas A3 inference products | × |
| Ascend 950PR | √ |
| Ascend 950DT | √ |

## Upstream and Downstream APIs

The input factors come from the [Spotrf factorization](spotrf.md); for inversion, see [Spotri](spotri.md); see [Cpotrs](cpotrs.md) for the complex version.

## Function Description

`aclsolverSpotrs` solves a real linear system using the successfully factorized Cholesky factors:

$$
A_0 X=B,\qquad A_0=L L^T\ \text{or}\ A_0=U^T U.
$$

The parameter `A` holds L or U, which must be the factors obtained from factorizations such as [Spotrf](spotrf.md#ascend-950-api);
the original matrix is denoted as `A_0`. The factors are read-only, and B is overwritten with X in place.

- Example \
    The raw matrix $A_0$ is the same matrix as in the [Sgetrf example](sgetrf.md) (symmetric positive definite):
    ```
    [4.0, 3.0, 2.0, 1.0
     3.0, 4.0, 3.0, 2.0
     2.0, 3.0, 4.0, 3.0
     1.0, 2.0, 3.0, 4.0]
    ```

    The input "A" is the lower triangular factor L obtained from its Spotrf factorization:
    ```
    [2.0,       0.0,       0.0,       0.0
     1.5,       1.32287566, 0.0,       0.0
     1.0,       1.13389342, 1.30930734, 0.0
     0.5,       0.94491118, 1.09108945, 1.29099445]
    ```

    The input "uplo" is: ACLSOLVER_FILL_MODE_LOWER\
    The input "n" is: 4\
    The input "nrhs" is: 1\
    The input "B" is:
    ```
    [10.0
      8.0
      8.0
     10.0]
    ```

    After invoking the "aclsolverSpotrs" operator, \
    the output "B" is the solving result (the solution of $A_0 X=B$):
    ```
    [ 3.0
     -1.0
     -1.0
      3.0]
    ```

    The preceding values satisfy $L L^T=A_0$ and $A_0 X=B$ (verifiable with numpy/scipy).

## Function Prototype

```cpp
aclsolverStatus_t aclsolverSpotrs(
    aclsolverHandle_t handle, aclsolverFillMode_t uplo,
    int n, int nrhs, const float *A, int lda,
    float *B, int ldb, int *devInfo);
```

## Parameter Description

| Parameter | Input/Output | Memory Location and Description |
|:---|:---:|:---|
| `handle` | Input | A handle created by `aclsolverCreate` and associated with the computation stream |
| `uplo` | Input | `ACLSOLVER_FILL_MODE_LOWER` or `ACLSOLVER_FILL_MODE_UPPER` (enums 0/1, only these two values), specifying the triangle where L or U in A is located, and it must be consistent with the factorization |
| `n` | Input | The matrix order, `0 <= n <= 4096`; `ACLSOLVER_STATUS_INVALID_VALUE` is returned when over the limit |
| `nrhs` | Input | The number of right-hand side columns, `0 <= nrhs <= 128`; over-limit values return `ACLSOLVER_STATUS_INVALID_VALUE` and write `info = -3` |
| `A` | Input | Device FLOAT32 factors, column-major `A[i+j*lda]`, with at least `lda*n` elements |
| `lda` | Input | The column stride of the factors (number of float elements), `max(1,n) <= lda <= 16384`; exceeding the range returns `ACLSOLVER_STATUS_INVALID_VALUE` |
| `B` | Input/output | Device FLOAT32, column-major `[n,nrhs]`, with at least `ldb*nrhs` elements; X is returned |
| `ldb` | Input | The column stride of B (number of float elements), `max(1,n) <= ldb <= 16384`; exceeding the range returns `ACLSOLVER_STATUS_INVALID_VALUE` |
| `devInfo` | Output | A Device `int*`, one status value; read after the stream is synchronized. <strong>It cannot be nullptr</strong> (if null, `ACLSOLVER_STATUS_INVALID_VALUE` is returned; devInfo is the 8th non-handle parameter) |

## Return Values

For the API return values, see the [common conventions](cholesky.md#common-api-conventions).
`devInfo=0` indicates the parameters pass the checks; a negative value is the number of the first invalid parameter, starting from 1 per
`uplo,n,nrhs,A,lda,B,ldb,devInfo`.
This API does not re-judge the positive definiteness of the factors or detect zero diagonals, and the success of the factorization must be confirmed before the invocation.

## Operator Constraints

- Only FLOAT32 is supported; the valid storage of the factors, B, and info must not overlap.
- Only the selected triangle of A is read; all storage of A, the other triangle, and padding remain unchanged.
  The padding of B remains unchanged.
- A and B can be null when `n=0` or `nrhs=0`; the other parameters are still validated, and `devInfo` must still be provided and written as 0.
- There is no public workspace query or workspace parameter; reusable buffers inside the handle are used when needed.
- A successful return means it has been queued, and the computation stream must be synchronized before reading X, info, or releasing the buffers.

## Invocation Example

For the complete code, see [`cholesky_test.cpp`](../../tests/cholesky/cholesky_test.cpp).
The following follows the `Check(int)` of the sample; `dFactor` is the Device factor after successful factorization,
`dB` already holds the right-hand side, `dInfo` is a Device scalar, and `handle` has been associated with `stream`.

```cpp
Check(aclsolverSpotrs(handle, uplo, n, nrhs, dFactor, lda, dB, ldb, dInfo));
Check(aclrtSynchronizeStream(stream));
int info = 0;
Check(aclrtMemcpy(&info, sizeof(info), dInfo, sizeof(info), ACL_MEMCPY_DEVICE_TO_HOST));
// When info == 0 and the factors are valid, dB holds the column-major solution matrix X; dFactor remains unchanged.
```

## Build and Run

Execute in the root directory of the solver repository where the [environment and dependency preparation](../../tests/cholesky/README_en.md#compile-and-run) has been completed:

```bash
bash build.sh --soc=ascend950 --ops=cholesky --run
```

This API is run through the shared `cholesky_test`; `--ops` specifies the test directory name `cholesky`.
