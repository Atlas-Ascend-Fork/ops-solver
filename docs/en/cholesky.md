# Ascend 950 Cholesky APIs

- [Single-Precision Complex Cholesky](#single-precision-complex-cholesky): `aclsolverCpotrf/Cpotrs/Cpotri` and the batched APIs.
- [Single-Precision Real Cholesky](#single-precision-real-cholesky): `aclsolverSpotrf/Spotrs/Spotri` and the batched APIs.

The two groups of APIs share the solver handle and computation stream, and each maintains its own parameter, info, and workspace conventions.
Host invocations on the same handle must be serialized. Handle destruction first reclaims the complex buffers following the synchronization and retry rules,
and after success, releases the event buffer pool of the real APIs; when complex reclamation fails, both types of unreleased resources are retained until the Destroy retry.

## Single-Precision Complex Cholesky

This document describes the C APIs of Ascend950. For the parameters and invocation examples of the A2/A3 C++ factorization API, see [Cpotrf](cpotrf.md).

Ascend 950PR/Ascend 950DT share the dav-3510 / arch35 implementation, and the build entry is `--soc=ascend950` for both.

This implementation uses the C ABI of the public header file `include/cann_ops_solver.h`.
`aclsolverFloatComplex` consists of two FP32 components real and imag, is 8 bytes in size, naturally aligned to 4 bytes, with field offsets 0 and 4.
This layout is consistent with the size and alignment of `std::complex<float>` of the in-repo C++ APIs, and the public header file checks it at compile time.
Device buffers can reuse this storage layout; host objects should copy the components or convert by value, and must not dereference through unrelated types.
Matrices are column-major; `ACLSOLVER_FILL_MODE_LOWER=0`, `UPPER=1`.

| Computation API | Query API | Input and Output |
| --- | --- | --- |
| [`aclsolverCpotrf`](cpotrf.md) | [`aclsolverCpotrf_bufferSize`](cpotrf.md) | Reads the selected triangle of A, and generates L or U in place; the imaginary part of the diagonal is zero |
| [`aclsolverCpotrs`](cpotrs.md) | None | Reads L or U, keeps A unchanged, and updates B in place; supports 0≤nrhs≤128 |
| [`aclsolverCpotri`](cpotri.md) | [`aclsolverCpotri_bufferSize`](cpotri.md) | Reads L or U, and generates the selected triangle of the inverse of the original matrix in place |
| [`aclsolverCpotrfBatched`](cpotrf_batched.md) | None | Aarray is a pointer array on the device, and info is a per-matrix device array |
| [`aclsolverCpotrsBatched`](cpotrs_batched.md) | None | Aarray and Barray are device pointer arrays. Non-empty batches support only nrhs=1, and info is a Device `int*` (the entry checks for at least `max(1, batchSize)` integers, and currently writes only the first slot) |

Workspace ownership of each API:

| API | workspace |
|---|---|
| `aclsolverCpotrf_bufferSize` | Query, returns the required number of aclsolverFloatComplex elements |
| `aclsolverCpotrf` | Provided by the caller |
| `aclsolverCpotrs` | Internally reused by the handle |
| `aclsolverCpotri_bufferSize` | Query, returns the required number of aclsolverFloatComplex elements |
| `aclsolverCpotri` | Provided by the caller |
| `aclsolverCpotrfBatched` | Internally reused by the handle |
| `aclsolverCpotrsBatched` | Internally reused by the handle |

The Lwork unit of `Cpotrf/Cpotri` is the aclsolverFloatComplex element. Allocate using the corresponding bufferSize return value, and do not treat it as the number of bytes.

All APIs support 0≤n≤4096. For the value and upper limit of `batchSize` of the batched APIs, see their respective API pages.
A batched upper limit of one API must not be applied to all APIs. The total amount of inputs, outputs, and internal workspaces must also fit the actually available HBM.
A valid dimension combination does not mean the device necessarily has sufficient capacity, and internal workspace allocation failure returns `ACLSOLVER_STATUS_ALLOC_FAILED`.
lda/ldb must satisfy max(1,n) <= lda/ldb <= 16384; exceeding the range returns ACLSOLVER_STATUS_INVALID_VALUE. The padding area remains unchanged, and the unselected triangle does not participate in computation.
Computation is executed asynchronously on the caller's stream bound to the handle; the handle must have bound a non-null stream through `aclsolverSetStream` (`nullptr` is rejected). A handle not bound to a stream returns `ACLSOLVER_STATUS_INVALID_VALUE`, and does not fall back to the default stream.
Concurrent use of the same handle across Host threads is not supported. Query, SetStream, computation, and Destroy must be serialized by the caller;
Destroy must not overlap with any access to the handle by other threads, and a destroyed handle must not be used again.
Different handles can be used concurrently under their respective valid CANN contexts.
Creation, computation, and destruction of the same handle must be performed in the CANN Context it belongs to, and cross-Context reuse is not supported.

Invoke `aclsolverCpotrf_bufferSize` and `aclsolverCpotri_bufferSize` before factorization and inversion respectively.
The returned lwork is counted in complex elements, and the caller allocates lwork×sizeof(aclsolverFloatComplex) bytes.
The query does not start device tasks. The internal workspaces of non-batched solving, batched factorization, and batched solving are reused by handle and stream; when expanding, first synchronize the stream and release the old buffer, then reallocate with no less than 2 times the old capacity (and no less than this request),
and only when that synchronization fails is the old buffer left to `aclsolverDestroy` to release after the related tasks complete. The caller should destroy the handle first, then destroy its stream.
Destroy records the first error and continues reclaiming other blocks confirmed to be no longer in use; when stream synchronization fails, Device synchronization is attempted.
Blocks that cannot be confirmed complete or whose release failed are still held by the handle, and unsynchronized release is not performed.
A valid handle is still held by the caller after a failed return, only for retrying Destroy after the Runtime error is cleared, and computation must not be submitted again;
blocks that have been successfully reclaimed will not be released again. Even if all blocks have been reclaimed, a retry is required after a failed return to release the Host handle.

The host return status must be checked first: only when SUCCESS is returned and the stream completes successfully is the numerical info valid.
When allocation, initialization, or execution fails, info is undefined, and success cannot be concluded even if its value is 0.
Under the preceding success conditions, info=0 indicates success; a factorization info>0 is the 1-based index of the earliest non-positive definite leading principal minor, and the preceding columns have been completed;
for complex inversion `Cpotri`, info>0 is the 1-based index of the first invalid diagonal element (non-positive real part, non-zero imaginary part, or non-finite real/imaginary part).
Invalid parameters return `ACLSOLVER_STATUS_INVALID_VALUE`, and asynchronously record the negative parameter position when the handle and stream are valid and info is writable;
the position does not count handle. The write scope of Host parameter errors of batched factorization differs between the real and complex families: real `SpotrfBatched` writes the same negative number to all infoArray slots when `batchSize>0`
(the BatchedErrorCount of cholesky_host.cpp), writes nothing when `batchSize=0`, and writes only the first slot for negative values;
the parameter error path of complex `CpotrfBatched` writes only the first element of infoArray (the single-slot InfoKernel of Finish on the cpotrf side), and the valid path writes slot by slot per matrix; `CpotrsBatched` currently writes only the first slot `info[0]`, but both entries check for at least `max(1, batchSize)` integers (#670). See their respective operator pages.
Empty scales return successfully per the API constraints; nrhs!=1 of a non-empty batched solve returns info=-3.

### Capacity Constraints of Batched Factorization

The order and batch upper limits constrain parameters separately, and do not mean that the Cartesian product of both can be executed on the device.
The matrix storage of a non-empty batched factorization is at least `8 * lda * n * batchSize` bytes.
When `n<=32` or `n<=64 && batchSize>=16`, no internal workspace is needed; for other paths let
`p=ceil(n/16)*16`, and the workspace requirement this time is `8 * 130 * p * batchSize` bytes.
The device pointer table, info, existing handle cache, other callers' buffers, and runtime usage must also be counted;
both the remaining HBM and the contiguously allocatable space may limit the actually executable scale, so no fixed maximum batch can be promised based on this.

For example, the parameters `n=lda=4096, batchSize=1000000` are individually valid, but the matrices alone require about 134.22 TB,
and the workspace requires another about 4.26 TB, which cannot fit into a 128 GiB 950PR at the same time. Submit in batches according to the actually available capacity.
An internal `aclrtMalloc` failure returns `ACLSOLVER_STATUS_ALLOC_FAILED` and records an ERROR;
at this point `info` is undefined. Even if an asynchronous initialization has written it to 0, it does not indicate the factorization succeeded.

For the build and actual device test entry, see [tests/utils/cholesky/README_en.md](../../tests/utils/cholesky/README_en.md).

## Single-Precision Real Cholesky

### API Navigation

This directory provides the API descriptions separately in the in-repo `docs/zh/<API>.md` manner,
and this page retains the algorithm design and resource management descriptions shared by this group of APIs.

| Computation API | Query API | API Description |
|---|---|---|
| `aclsolverSpotrf` | `aclsolverSpotrf_bufferSize` | [Spotrf: Cholesky Factorization](spotrf.md#ascend-950-api) |
| `aclsolverSpotrs` | None | [Spotrs: Solving Based on the Factors](spotrs.md) |
| `aclsolverSpotri` | `aclsolverSpotri_bufferSize` | [Spotri: Inversion Based on the Factors](spotri.md) |
| `aclsolverSpotrfBatched` | None | [SpotrfBatched: Batched Factorization on Pointer Arrays](spotrf_batched.md) |
| `aclsolverSpotrsBatched` | None | [SpotrsBatched: Batched Single-RHS Solving on Pointer Arrays](spotrs_batched.md) |

Each API description includes product support, functions, complete prototypes, parameter locations and layouts, return values, constraints, and invocation examples.

950 implementation directory: `src/cholesky/arch35/`.
API declarations: [cann_ops_solver.h](../../include/cann_ops_solver.h).
Invocation samples and general tests: [tests/cholesky/README_en.md](../../tests/cholesky/README_en.md).
Offline dependency preparation: [CATLASS](../../tests/cholesky/README_en.md#environment-and-dependencies).

The implementation directly launches native AscendC SIMD, SIMT, and CATLASS Cube kernels through C APIs.
Input generation, CPU golden, and TorchNPU buffer management are used only in test programs.

### Build and Directory Organization

The in-repo [directory description](install/dir_structure.md) allows one directory under `src/` to carry one type of solving capability.
These five computation APIs share panel factorization, triangular solving, Cube products, and buffer pools, uniformly placed in
`src/cholesky/arch35/`; `arch35` is selected by `--soc=ascend950`.
The seven public declarations are uniformly located in `cann_ops_solver.h`, consistent with other in-repo APIs.
Builds of other supported SOCs collect `src/cholesky/cholesky_unsupported.cpp`, retaining the seven public symbols,
but do not compile or link the 950 kernels, the SIMT library, or CATLASS dependencies. A non-null handle invocation returns
`ACLSOLVER_STATUS_ARCH_MISMATCH`, and a null handle preferentially returns `ACLSOLVER_STATUS_HANDLE_IS_NULLPTR`;
in both cases, matrices are not accessed and outputs such as `Lwork` and Device info are not overwritten.

`tests/cholesky/` follows the in-repo three-part organization of `${op_name}_test`, `data/gen_data.py`,
and `data/verify_result.py`, with one native sample invoking all five computation APIs and two query APIs.
`build.sh --ops` corresponds to the test subdirectory, and `--ops=cholesky` enables this test project;
this parameter itself does not filter the operator source code of the library. The source files of the library are still collected and compiled by the in-repo CMake according to the SOC.

After completing the [CANN environment](install/quick_install.md) and
[CATLASS offline preparation](../../tests/cholesky/README_en.md#environment-and-dependencies) in the repository root directory, execute:

```bash
# Build the common library and the invocation samples of this group of APIs, and install to build_out/.
bash build.sh --soc=ascend950 --ops=cholesky
# Build and run the standard data generation, five-API sample, and LAPACK residual verification.
bash build.sh --soc=ascend950 --ops=cholesky --run
```

Each invocation of `build.sh` rebuilds `build/`. There is no need to compile separately by the five C API names,
and no need to create duplicate projects such as `tests/spotrf/`.
For detailed operations and installation artifacts, see the [Test Description](../../tests/cholesky/README_en.md#compile-and-run).

### Common API Conventions

The calling program includes `cann_ops_solver.h`, first initializes ACL, sets the device, creates the stream and solver handle,
and then invokes `aclsolverSetStream`. For the complete code, see the [C API sample](../../tests/cholesky/cholesky_test.cpp).

The `uplo` type and return status definitions are in `cann_ops_solver_common.h`:

```cpp
typedef enum {
    ACLSOLVER_FILL_MODE_LOWER = 0,
    ACLSOLVER_FILL_MODE_UPPER = 1
} aclsolverFillMode_t;
```

| Return Value | Meaning |
|---|---|
| `ACLSOLVER_STATUS_SUCCESS` | The query completes or the computation has been submitted; it does not mean the asynchronous numerical computation necessarily succeeds |
| `ACLSOLVER_STATUS_HANDLE_IS_NULLPTR` | The real-family handle is null, and Device info is not written |
| `ACLSOLVER_STATUS_NOT_INITIALIZED` | The complex-family handle is null (QueryWorkspace and Finish of utils/cholesky/cholesky.h uniformly return this code for `!handle`), and Device info is not written |
| `ACLSOLVER_STATUS_ARCH_MISMATCH` | The current library is built for a non-950 SOC; matrices are not accessed and outputs are not overwritten |
| `ACLSOLVER_STATUS_INVALID_VALUE` | The parameters do not satisfy the constraints of the corresponding API |
| `ACLSOLVER_STATUS_INTERNAL_ERROR` | When the complex-family entry validates the Device range of info, the pointer attribute/range query fails (`DevicePointer`/`DeviceSpan`, #670); Device info is not written |
| `ACLSOLVER_STATUS_ALLOC_FAILED` | Resource allocation fails when an internal buffer is needed |
| `ACLSOLVER_STATUS_EXECUTION_FAILED` | Thread-level launch error, internal device resource query, or event operation failure |

Before each public computation call returns, thread-level launch errors are checked through `aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL)`.
It does not clear the Runtime errors the caller already has, and does not change asynchronous computation to synchronous.
After an execution failure return, the value of info cannot be used as the basis for computation success; after the error cause is eliminated, the caller cleans up the thread error per CANN conventions.
Asynchronous device running errors still require checking the return value of `aclrtSynchronizeStream`.
Host invocations on the same handle (including computation, SetStream, and Destroy) must be externally serialized by the caller;
different handles can be used concurrently in a valid CANN context. Serialized Host calls can be asynchronously queued to different streams,
and internal buffers use events to determine whether they can be reused across streams; Destroy must be performed after all Host calls return, and the related streams remain valid until destruction completes.
The matrix, workspace, Device pointer array, and info are all on the Device; only the `Lwork`
output of bufferSize is on the Host. The caller must ensure that buffers and pointer slots remain valid before the stream completes, and avoid concurrently modifying the same output.
The info number of a parameter error does not count `handle`, and is subject to the order in each API description.

### APIs and Storage

| API | Input and Output | workspace |
|---|---|---|
| `aclsolverSpotrf_bufferSize` | The Host returns the required number of FLOAT32 elements | Query |
| `aclsolverSpotrf` | Factorizes the selected triangle into L or U in place | Provided by the caller |
| `aclsolverSpotrs` | The factor A is read-only, and B is overwritten in place with X | Internally reused by the handle |
| `aclsolverSpotri_bufferSize` | The Host returns the required number of FLOAT32 elements | Query |
| `aclsolverSpotri` | Overwrites the selected triangle factor in place with the same-side triangle of the inverse matrix | Provided by the caller |
| `aclsolverSpotrfBatched` | Device pointer array, per-matrix factorization and info | Internally reused by the handle |
| `aclsolverSpotrsBatched` | Two Device pointer arrays, factors read-only, in-place solving | No internal GM scratch |

FLOAT32, column-major, `A[i + j * lda]`; `lda/ldb` must satisfy `max(1,n) <= lda/ldb <= 16384`, and exceeding the range returns `ACLSOLVER_STATUS_INVALID_VALUE`.
The dimension constraint is `0 <= n <= 4096`; single-matrix solving is `0 <= nrhs <= 128`.
Valid computation requires positive n and nrhs; n=0 or single-matrix nrhs=0 is a valid empty problem.
Valid problems of batched solving support only `nrhs=1`, and the empty problem constraints are in the corresponding API descriptions.
Batched slots can point to non-contiguous, independently allocated Device data; the output matrices must be independent of each other.
The Host selects the task partitioning based on dimensions, hardware core count, available HBM, and memory budget, and does not read test case numbers.

`uplo=LOWER` computes `A=L Lᵀ`; `UPPER` computes `A=Uᵀ U`.
The other half triangle does not participate in computation. The implementation retains that half triangle and the leading-dimension padding; solving retains all factors.

Computation is queued on the stream associated with the handle. A successful return means it has been submitted, and the stream must be synchronized before reading outputs and info.
Single-matrix info: 0 for success, `-i` for invalid parameters; factorization failure and inversion zero diagonal are the 1-based index of the first failure position.
Batched factorization returns info slot by slot, retaining the factorization columns completed before the failure position.
Empty problems return success per the parameter contract; `SpotrfBatched(batchSize=0)` allows infoArray to be empty,
and batched solving requires a non-null info pointer—for batchSize>0, a Device int array with at least batchSize slots (for the write semantics, see "Batched Errors and Internal Resource Conventions" below; for a valid empty problem, batchSize=0 leaves info unchanged and n=0 with batchSize>0 writes only info[0]=0; nothing is written on the parameter error path when batchSize=0).
The first invalid parameter is returned preferentially.

The Lwork unit of `Spotrf/Spotri` is the float element. Allocate using the bufferSize return value, and do not treat it as the number of bytes.
Factorization needs no external workspace when `n<=64`; other factorization queries are `127+2*pitch²`,
and inversion is `127+3*pitch²`, where `pitch=ceil(n/16)*16`.
The extra 127 elements allow aligning to 512 bytes within the provided space.

### Factorization Path

```mermaid
flowchart TD
    A[*Validate parameters and empty problems*] --> B{*Matrix order*}
    B -->|*1 to 8*| C[*SIMT per-matrix factorization*]
    B -->|*9 to 32*| D[*SIMD four matrices per group<br/>save four columns in registers then update*]
    B -->|*33 to 64*| E[*UB holds the matrix<br/>panel factorization with compact layout*]
    B -->|*65 to 128*| F[*Factorize the first 64-column panel<br/>solve the blocks below the panel*]
    F --> G[*Cube computes the tail block Gram*]
    G --> H[*UB updates and factorizes the tail block*]
    B -->|*Greater than 128*| P{*Batched API or not*}
    P -->|*Yes*| Q[*Keep the original matrix layout*]
    Q --> R[*Cube computes the product of the current panel and previous factors*]
    R --> S[*Subtract the product and factorize the panel<br/>solve the blocks below it and write back in place*]
    S --> T{*More panels*}
    T -->|*Yes*| R
    T -->|*No*| N[*Write back completed columns and info*]
    P -->|*No*| I[*Convert the selected triangle to the internal row-major lower triangle*]
    I --> J[*Factorize the 64-column panel*]
    J --> K[*Solve the blocks below the panel*]
    K --> L[*Cube computes Gram<br/>SIMD updates the remaining triangle*]
    L --> M{*More panels*}
    M -->|*Yes*| J
    M -->|*No*| N
```

Medium matrices only stage the tail block products, avoiding copying two complete matrices for each batched slot.
Large matrix factorization uses 64 columns as a panel, and matrix products use FP32 Cube with HF32 disabled.
Batched large matrices use the left-looking algorithm: the product with the previously completed factors is computed only when processing the current panel.
The unprocessed triangle still holds the original input, avoiding updating and moving the whole remaining triangle for each panel.
Each simultaneously processed matrix needs only a product buffer of `pitch*64` floats.
Batched tasks claim slots with a persistent grid, not affected by the block count upper limit of a simple grid expanded by batch.

### Solving and Inversion

Solving sequentially performs forward and backward triangular solving. Very small matrices and batched tasks with many small matrices use SIMT.
For orders 9..128 when the number of matrices does not exceed the hardware Vector core count, the SIMD path that holds the RHS in registers is executed in parallel for each RHS; single-RHS batched tasks of orders 33..128 also use this component.
Large matrices first solve the RHS within the panel, then update the data outside the panel;
a single RHS uses SIMD, and multiple RHS use shared Cube products and coalesced SIMT subtraction.
Panel updates with four columns per group reduce repeated UB accesses, and tail blocks are still processed by the actual width.

```mermaid
flowchart TD
    A[*Read-only factors and RHS*] --> B[*Forward panel solving*]
    B --> C[*Update the unsolved RHS*]
    C --> D{*Forward completed*}
    D -->|*No*| B
    D -->|*Yes*| E[*Backward panel solving*]
    E --> F[*Update the RHS of previous panels*]
    F --> G{*Backward completed*}
    G -->|*No*| E
    G -->|*Yes*| H[*Output X in place*]
```

Inversion uses the identity matrix as the RHS, reusing the preceding triangular solving components.
Below order 128, each unit RHS is handed to the same SIMD solving component; for larger matrices, the factors are converted once, using Cube panel updates.
A single thread checks the first non-finite or non-positive diagonal; subsequent kernels on the same stream observe info, and do not write back the input on failure.

### Layout, Resources, and Lifecycle

Factorization and multi-RHS panels first accumulate the rank-four products, then update the matrix or RHS; a single-RHS update first accumulates
the dot products of the whole panel, then subtracts from the RHS. This reduces FP32 rounding errors from continuously subtracting small products from large numbers,
without adding kernel entries or workspace. VF factorization directly saves the computed diagonal square roots; SIMT small matrices compute the square root residual with FMA
and correct once, and multiply-subtract also uses fused multiply-add, reducing the propagation of factor errors into the two triangular solvings.
Small matrix triangular solving retains the original RHS, accumulates dot products in separate registers and subtracts only once, avoiding repeated rounding of
the diagonal items of the unit RHS during inversion.
The standard sample uses LAPACK residual checks; extended tests cover API contracts and storage isolation.

GM stride and address products are computed in 64 bits. Single-matrix factorization and inversion of large matrices pack the selected factors into a
row-major lower triangle, with the index `row*pitch+col`; batched factorization directly uses the caller's column-major layout.
The internal GM pitch is aligned to 16 floats.
The UB panel uses a stride of 72 floats, and wider transfer buffers use a stride of 136 floats.
The 16×8 FP32 transpose reuses the licensed CANNBot template; VF operations use the verified compact panel layout.
status uses separate DMA reads and writes, avoiding small integers overwriting adjacent batch info through cache-line read-modify-write.
All UB allocations are below the available UB capacity of Ascend 950, and tail blocks use valid element masks and the actual DMA length.

Batched factorization processes at most 4096 matrices simultaneously, and limits scratch to `min(8 GiB, freeHBM/8)`.
This is only a wave partitioning strategy, not an upper limit on the input batchSize; any batch size is still executed slot by slot.
The buffer pool inside the handle is reused according to the required capacity. Same-stream dependencies follow intra-stream order, and different streams must wait for the old events to complete before reuse.
Destroying the handle waits for the events corresponding to the buffers, and then releases them; abnormal buffers that cannot be confirmed complete are isolated, avoiding premature release.
The caller workspaces of factorization and inversion do not enter the pool, and users must ensure they remain valid until the end of this asynchronous computation.

### Files and References

| File | Responsibility |
|---|---|
| `src/cholesky/arch35/cholesky_host.cpp` | Parameters, workspace, wave partitioning, pool lifecycle, and public APIs |
| `src/cholesky/arch35/cholesky_vector.cpp` | SIMD panels, layout conversion, solving, and updates |
| `src/cholesky/arch35/cholesky_cube.cpp` | CATLASS implementation of Gram and triangular solving products |
| `src/cholesky/arch35/cholesky_simt.cpp` | SIMT small matrices, info, inversion, and subtraction |
| `src/cholesky/arch35/cholesky_internal.h` | Shared sizes, task parameters, and launch declarations |

Refer to the native development, performance, and code review guides of [CANNBot](https://gitcode.com/cann/cannbot-skills),
and the 950 FP32 matmul templates of [CATLASS](https://gitcode.com/cann/catlass).
`transpose_transdata_5hd_021axis.h` retains the original license and source commit; the operator flow and design documents are written for this task.
Development and acceptance use the official CANN 9.0.0; pure SIMT independent device linking requires the main library and `libcholesky_simt.so` to be deployed together.

### Batched Errors and Internal Resource Conventions

For non-empty SpotrfBatched and SpotrsBatched calls, the Host copies the Device pointer arrays to Host memory and waits for the copies on the handle’s stream before checking matrix storage for overlap. This wait can also include earlier work queued on the same stream. Computation is still submitted asynchronously.

SpotrsBatched requires a non-null info pointer. For batchSize>0, provide a Device int array with at least batchSize slots.
Host parameter errors write the same negative number to all slots when batchSize>0, write nothing when batchSize=0, and write only the first slot for negative batchSize (#681 convention).
For a valid empty problem, batchSize=0 leaves info unchanged. When n=0 and batchSize>0, only info[0] is set to 0.
The device-side pointer slot check traverses all slots in parallel before computation, and finally a single thread writes the global result into the first slot:
thread blocks select 128 to 1024 threads based on the batch size to amortize the reads of the long pointer array; the reduction traverses only the actual number of threads.
The check uses at most 4 KiB of intra-block shared memory, and does not add GM workspace.
When any A slot is empty, info[0]=-4 is written; otherwise when any B slot is empty, info[0]=-6 is written, with the same priority for all dimensions; slots other than the first slot are not written by this check and retain their pre-invocation values.
At this point the RHS is not modified; matrix indices are not returned through info, and the caller must fix the pointer array as a whole and invoke again.
The Device null-slot check is separate from the Host pointer-array copy and overlap validation. The Device check does not add kernel types or launches.

Host parameter errors of SpotrfBatched fill all slots with the same negative code when batchSize>0 and infoArray is writable;
batchSize=0 writes no slots, and negative batchSize writes only the first slot when infoArray is non-null.
When the Device detects an empty Aarray[b], it writes only infoArray[b]=-3, skips that matrix, and normally factorizes the other valid matrices.
This per-slot error does not change the API return status of successful queuing; even if all slots are empty, it is handled by the per-slot rules.
A null Aarray itself is a Host parameter error, and the API returns INVALID_VALUE; the caller must distinguish the two error types by combining the return status and
the synchronized per-item info, and must not judge only by the negative code or the number of same-code slots.
Negative numbers correspond to the parameter positions of each API: the Aarray of factorization is the 3rd parameter, and the Aarray of solving is the 4th parameter.
The empty slot guard does not validate the validity of non-null addresses or storage overlaps.
The numerical errors of the matrices themselves are still returned slot by slot as positive pivot numbers.

Each raw allocation in the pool additionally reserves 511 bytes, the actual working pointer is aligned to 512 bytes, and the original address is used at release.
Shrink the old capacity only after new memory, events, and cache records are all created successfully; on failure, keep the reusable old blocks.
All CATLASS products use the fixed-version overwrite write semantics of ElementSrc=void (beta=0):
the first K tile initializes L0C, the output overwrites GM, and the old product is not read. This convention must be retained when modifying the epilogue.
The standard contract regression additionally pollutes the external workspace with NaN and non-zero values, verifying that results do not depend on old content.
