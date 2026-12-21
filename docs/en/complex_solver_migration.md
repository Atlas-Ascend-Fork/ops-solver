# Complex Solver API Migration

## Breaking Change

`aclsolverCgetrf`, `aclsolverCgetri`, `aclsolverCgetriBatched`, and `aclsolverCmatinvBatched` have updated signatures and memory semantics.
Legacy callers need to modify the source code, and recompile and link with the header file and library of the same version; legacy binaries are incompatible with the new library.
These four APIs currently accept only the Ascend950 series, and other architectures return `ACLSOLVER_STATUS_ARCH_MISMATCH`.

| Item | Legacy API | Current API |
| --- | --- | --- |
| Return value | `aclError`, with `ACL_SUCCESS` for success | `aclsolverStatus_t`, with `ACLSOLVER_STATUS_SUCCESS` for success |
| Complex type | `std::complex<float>` | `aclFloatComplex { float real; float imag; }` |
| Dimension type | `int64_t` | `int`, passed in after being checked against the valid range of each API |
| Matrix and status memory | Host pointers, with the transfer managed internally | Caller-managed Device matrices, pivots, workspace, and `info` |
| Matrix layout | The contiguous layout of the original API | Column-major, `A[col * lda + row]`, with leading dimension padding allowed |
| Single-matrix inversion input | Raw matrix, with factorization executed internally | Completed LU and matched pivots; invoke `Cgetrf` first for a raw matrix |
| Single-matrix workspace | Managed internally | First query `*_bufferSize`, and allocate Device space by the number of complex elements |
| Batched input/output | Contiguous matrix buffer | Device pointer array; each item of the array is also a Device address |
| Batched status | The legacy implementation only clears the first item | Each matrix corresponds to one Device `int` status |
| Direct inversion of small matrices | `n ≥ 32` delegates to the batched API | `CmatinvBatched` supports `n ≤ 32`, and out-of-range values return a parameter error |

## Migration Steps

1. Initialize CANN, select the Device, and create the solver handle.
2. For a single matrix, query the workspace before allocating `A` or binding the stream. Both `bufferSize` APIs allow `A=nullptr`, and `Lwork` is written to the Host by the query entry. The number of allocated bytes is `size_t(Lwork) * sizeof(aclFloatComplex)`; the space can be omitted when the query result is 0.
3. Bind the caller's stream before computation, convert the raw Host data to column-major `aclFloatComplex`, and then allocate Device memory and copy the input. Converting only the pointer type does not complete the data migration.
4. When inversion is needed, first perform LU factorization, and then pass the factorization result and the corresponding Device pivots to `Cgetri` or `CgetriBatched`. Pass a null pivot pointer for both factorization and inversion without pivoting.
5. For batched APIs, first construct the Device address list of each matrix, and then copy the list to the Device. Each output matrix is independent, and the input and output do not overlap.
6. Check the return value against `ACLSOLVER_STATUS_SUCCESS`, then synchronize the stream and read back Device `info`. `info > 0` indicates singularity, and `info < 0` indicates an invalid parameter. The input `info` memory itself must be valid.
7. All Device data remains valid until the corresponding stream completes; the caller releases it after completion.

## Single-Matrix Invocation Example

The following example is an invocation snippet: `handle` and `stream` have been created, `aclsolverSetStream(handle, stream)` has been set, and a column-major square matrix `dA` with `0 < n ≤ 4096`, `n` Device `int` pivots `devIpiv`, and one Device `int` status `devInfo` have been prepared.
All CANN invocations need to check `ACL_SUCCESS`, and solver invocations need to check `ACLSOLVER_STATUS_SUCCESS`. The snippet only shows the query, memory allocation, and API order. For complete error handling and resource release, see the [shared test implementation](../../tests/utils/complex_solver_test.h).

```cpp
int luWork = 0;
int inverseWork = 0;
aclsolverStatus_t status = aclsolverCgetrf_bufferSize(handle, n, n, nullptr, lda, &luWork);
// Check status before using the query result.
status = aclsolverCgetri_bufferSize(handle, n, nullptr, lda, &inverseWork);
// Check status; the two computations reuse the larger workspace.
int workElements = luWork > inverseWork ? luWork : inverseWork;
size_t workBytes = static_cast<size_t>(workElements) * sizeof(aclFloatComplex);
aclFloatComplex* workspace = nullptr;
aclError error = aclrtMalloc(reinterpret_cast<void**>(&workspace), workBytes,
                            ACL_MEM_MALLOC_HUGE_FIRST);
// Check error.
status = aclsolverCgetrf(handle, n, n, dA, lda, workspace, devIpiv, devInfo);
// Check status; synchronize and read back the LU status, and invert only after confirming non-singularity.
error = aclrtSynchronizeStream(stream);
int info = 0;
error = aclrtMemcpy(&info, sizeof(info), devInfo, sizeof(info), ACL_MEMCPY_DEVICE_TO_HOST);
// Check error and info == 0.
status = aclsolverCgetri(handle, n, dA, lda, devIpiv, workspace, workElements, devInfo);
// Check status; synchronize and read back the inversion status before using the result.
error = aclrtSynchronizeStream(stream);
error = aclrtMemcpy(&info, sizeof(info), devInfo, sizeof(info), ACL_MEMCPY_DEVICE_TO_HOST);
// Check error and info == 0, read the inverse matrix in dA, and then release resources.
error = aclrtFree(workspace);
```

## Relationship with Other APIs

This migration covers only the preceding four complex LU/inversion APIs and two query APIs.
The real LU APIs have been merged upstream through [PR !116](https://gitcode.com/cann/ops-solver/pull/116). `Sgetrf`, `Sgetri`, and the real batched inversion APIs also use Device column-major order, workspace queries, and the Device pivot/status conventions; invoke according to the specific parameters and ranges in each API document.
The Hermitian eigenvalue API `Cheevj` still uses its legacy convention, and does not belong to the real LU API family.

This branch has merged the upstream commits corresponding to !116, merging the common header file and API list section by section, and retaining the real and complex APIs, the common complex type, and the shared handle/status definitions.
Unifying the invocation conventions of `Cheevj` belongs to subsequent independent work, and is not implemented this time.

## API Details

- [Cgetrf and the workspace query](cgetrf.md)
- [Cgetri and the workspace query](cgetri.md)
- [CgetriBatched](cgetri_batched.md)
- [CmatinvBatched](cmatinv_batched.md)
