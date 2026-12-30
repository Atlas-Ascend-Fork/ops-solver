# Spotri

## Product Support

| Product | Supported |
|:---|:---:|
| Atlas 200I/500 A2 inference products, Atlas inference products, Atlas training products | × |
| Atlas A2 training products/Atlas A2 inference products | × |
| Atlas A3 training products/Atlas A3 inference products | × |
| Ascend 950PR | √ |
| Ascend 950DT | √ |

## Upstream and Downstream APIs

The input factors come from the [Spotrf factorization](spotrf.md); for solving based on the factors, see [Spotrs](spotrs.md); see [Cpotri](cpotri.md) for the complex version.

## Function Description

`aclsolverSpotri` computes the inverse matrix of the original symmetric positive definite matrix from the Cholesky factors:

$$
C=A_0^{-1},\qquad A_0=L L^T\ \text{or}\ A_0=U^T U.
$$

The parameter A takes L or U obtained from factorizations such as [Spotrf](spotrf.md#ascend-950-api) as the input, and returns the same-side triangle of C in place.
The other triangle and padding remain unchanged; when the complete inverse matrix is needed, the caller should mirror the output triangle to the other side.

- Example \
    The raw matrix $A_0$ is the same matrix as in the [Sgetrf example](sgetrf.md) (symmetric positive definite), and its lower triangular factor L is the same as in the [Spotrs example](spotrs.md):
    ```
    [2.0,       0.0,       0.0,       0.0
     1.5,       1.32287566, 0.0,       0.0
     1.0,       1.13389342, 1.30930734, 0.0
     0.5,       0.94491118, 1.09108945, 1.29099445]
    ```

    The input "uplo" is: ACLSOLVER_FILL_MODE_LOWER\
    The input "n" is: 4\
    After invoking the "aclsolverSpotri" operator, \
    the lower triangle of the output "A" is the lower triangle of $C=A_0^{-1}$ ($C=(L^{-1})^{T}L^{-1}$):
    ```
    [ 0.6,  0.0,  0.0,  0.0
     -0.5,  1.0,  0.0,  0.0
      0.0, -0.5,  1.0,  0.0
      0.1,  0.0, -0.5,  0.6]
    ```

    The upper triangle retains the original content per the API contract; mirroring the lower triangle to the upper triangle yields the complete inverse matrix,
    whose values are exactly consistent with the output of the [Sgetri example](sgetri.md) ($A_0 A_0^{-1}=I$, verifiable with numpy).

## Function Prototype

```cpp
aclsolverStatus_t aclsolverSpotri_bufferSize(
    aclsolverHandle_t handle, aclsolverFillMode_t uplo,
    int n, float *A, int lda, int *Lwork);

aclsolverStatus_t aclsolverSpotri(
    aclsolverHandle_t handle, aclsolverFillMode_t uplo,
    int n, float *A, int lda, float *Workspace, int Lwork, int *devInfo);
```

## Parameter Description

| Parameter | Input/Output | Memory Location and Description |
|:---|:---:|:---|
| `handle` | Input | A handle created by `aclsolverCreate` and associated with the computation stream |
| `uplo` | Input | `ACLSOLVER_FILL_MODE_LOWER` or `ACLSOLVER_FILL_MODE_UPPER` (enums 0/1, only these two values), specifying the triangle where the input factors and output inverse matrix are located, and it must be consistent with the factorization |
| `n` | Input | The matrix order, `0 <= n <= 4096` |
| `A` | Input/output | Device FLOAT32, column-major `A[i+j*lda]`, with at least `lda*n` elements; the query API does not modify A |
| `lda` | Input | The number of float elements between the start addresses of two adjacent columns, `max(1,n) <= lda <= 16384`; exceeding the range returns `ACLSOLVER_STATUS_INVALID_VALUE` |
| `Lwork` (query) | Output | A Host `int*`, returning the required number of float elements |
| `Workspace` | Input | A Device FLOAT32 temporary area, with at least `Lwork` elements |
| `Lwork` (computation) | Input | The actually provided number of float elements |
| `devInfo` | Output | A Device `int*`, one status value; read after the stream is synchronized. <strong>It cannot be nullptr</strong> (if null, `ACLSOLVER_STATUS_INVALID_VALUE` is returned; devInfo is the 7th non-handle parameter) |

## Return Values

For the API return values, see the [common conventions](cholesky.md#common-api-conventions).
`devInfo=0` indicates success; a positive value `k` indicates the position of the first non-finite or non-positive diagonal of the input factors (starting from 1), in which case A remains unchanged.
Negative values are numbered per `uplo,n,A,lda,Workspace,Lwork,devInfo`, reporting the first invalid parameter.
The query API has no `devInfo`, and parameter errors are reported only through the return value.

## Operator Constraints

- The input must be valid non-singular Cholesky factors, and only the FLOAT32 data type is supported.
- Non-null computation always requires the workspace. Independently invoke the bufferSize of this API, and do not reuse the query value of Spotrf.
- When `n=0`, the required workspace is 0, and A can be null; the Host output pointer of the query or the Device info of computation must still be provided.
- The workspace query does not access `A` and accepts `nullptr`, so it can run before `A` is allocated. The valid storage of workspace, `A`, and `info` must not overlap during computation.
- The workspace and input/output must remain valid until the associated computation stream completes.

## Invocation Example

For the complete code, see [`cholesky_test.cpp`](../../tests/cholesky/cholesky_test.cpp).
The following follows the `Check(int)` of the sample; `dFactor` is the Device factor after successful factorization,
`dInfo` is a Device scalar, and `handle` has been associated with `stream`.

```cpp
int lwork = 0;
Check(aclsolverSpotri_bufferSize(handle, uplo, n, dFactor, lda, &lwork));
float *workspace = nullptr;
if (lwork > 0) {
    Check(aclrtMalloc(reinterpret_cast<void **>(&workspace),
                      size_t(lwork) * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST));
}
Check(aclsolverSpotri(handle, uplo, n, dFactor, lda, workspace, lwork, dInfo));
Check(aclrtSynchronizeStream(stream));
int info = 0;
Check(aclrtMemcpy(&info, sizeof(info), dInfo, sizeof(info), ACL_MEMCPY_DEVICE_TO_HOST));
// When info == 0, the selected triangle of dFactor is the same-side triangle of the inverse of the original matrix.
if (workspace) Check(aclrtFree(workspace));
```

## Build and Run

Execute in the root directory of the solver repository where the [environment and dependency preparation](../../tests/cholesky/README_en.md#compile-and-run) has been completed:

```bash
bash build.sh --soc=ascend950 --ops=cholesky --run
```

Factorization, solving, inversion, and the batched APIs use the same build and standard invocation samples.
