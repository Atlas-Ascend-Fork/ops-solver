# Operator List

> Note:
>
> - **Operator directory**: all operator names use the lowercase underscore form; deliverables are split by type — source code under `src/<operator directory>/`, tests under `tests/<operator directory>/`, and description documents under `docs/en/<operator directory>.md`. The root `examples/` is a reserved sample directory (currently empty). For the directory introduction, see [Project Directory](./en/install/dir_structure.md).
> - **Hardware units** are listed in the table and each operator description. The legacy `aclsolverCheevj` API includes AI Core and Host CPU numerical computation branches. For details about AI Core, see "Concepts, Principles, and Terms > Hardware Architecture and Data Processing Principles" in [Ascend C Operator Development](https://hiascend.com/document/redirect/CannCommunityOpdevAscendC).
> - **Operator API list**: to facilitate operator invocation, CANN provides a set of C APIs for executing operators, prefixed with aclsolver. The API style refers to cuSolver.

All operator categories and the operator list provided by the project are as follows:

<table><thead>
  <tr>
    <th rowspan="2">Operator Category</th>
    <th rowspan="2">Operator Directory</th>
    <th colspan="2">Operator Implementation</th>
    <th rowspan="2">Hardware Unit for Operator Execution</th>
    <th rowspan="2">Description</th>
  </tr>
  <tr>
    <th>op_kernel</th>
    <th>op_host</th>
  </tr></thead>
<tbody>
  <tr>
    <td>solver</td>
    <td><a href="./en/cgetrf.md">cgetrf</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>LU factorization of a single-precision complex matrix, P * A = L * U; uses Ascend950 Device column-major order, explicit workspace, and Device pivots/status.</td>
  </tr>
  <tr>
    <td>solver</td>
    <td><a href="./en/cgetri.md">cgetri</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Inversion of a single-precision complex matrix. The input is the LU factors and pivots, and the inverse matrix is output in place; uses Ascend950 Device column-major order and explicit workspace.</td>
  </tr>
  <tr>
    <td>solver</td>
    <td><a href="./en/sgetrf.md">sgetrf</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>LU factorization of a single-precision real matrix, P * A = L * U; supports 950PR Device column-major order, workspace query, and Device pivots/INFO.</td>
  </tr>
  <tr>
    <td>solver</td>
    <td><a href="./en/xhetrf.md">xhetrf</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core / Host CPU (by precision)</td>
    <td>Factors complex Hermitian indefinite matrices with Bunch-Kaufman pivoting or with pivoting disabled.</td>
  </tr>
  <tr>
    <td>solver</td>
    <td><a href="./en/xsytrf.md">xsytrf</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core / Host CPU (by precision)</td>
    <td>Factors real or complex symmetric indefinite matrices with Bunch-Kaufman pivoting or with pivoting disabled.</td>
  </tr>
  <tr>
    <td>solver</td>
    <td><a href="./en/xsytrs.md">xsytrs</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core / Host CPU (by precision)</td>
    <td>Solves real or complex symmetric indefinite systems with one or more right-hand sides using existing factors.</td>
  </tr>
  <tr>
    <td>solver</td>
    <td><a href="./en/spotrf.md">spotrf</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Cholesky factorization of a single-precision matrix. Computes the LL^T factorization of the single-precision matrix A, A = L * L^T, where L is a lower triangular matrix and L^T is an upper triangular matrix.</td>
  </tr>
  <tr>
    <td>solver</td>
    <td><a href="./en/sgeqrf.md">sgeqrf</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>QR factorization of a single-precision matrix. Computes the QR factorization of the single-precision matrix A, A = Q * R, where Q is an orthogonal matrix and R is an upper trapezoidal matrix (upper triangular matrix for square matrices).</td>
  </tr>
  <tr>
    <td>solver</td>
    <td><a href="./en/cgeqrf.md">cgeqrf</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>QR factorization of a complex matrix. Computes the QR factorization of the complex matrix A, A = Q * R, where Q is a unitary matrix and R is an upper trapezoidal matrix (upper triangular matrix for square matrices).</td>
  </tr>
  <tr>
    <td>solver</td>
    <td><a href="./en/cungqr.md">cungqr</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Generation of the explicit orthogonal factor of a complex matrix. Constructs the first n columns of the complete unitary matrix from the first k Householder reflectors produced by Cgeqrf, obtains the m × n Q and overwrites A in place. Requires m >= n >= k >= 0. When k=0, the first n columns of the identity matrix are output.</td>
  </tr>
  <tr>
    <td>solver</td>
    <td><a href="./en/cungtr.md">cungtr</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Forms the single-precision unitary matrix Q in place from the reflectors returned by Chetrd.</td>
  </tr>
  <tr>
    <td>solver</td>
    <td><a href="./en/cunmqr.md">cunmqr</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Unitary transformation multiplication of complex matrices. Applies the Q or Q^H transformation to matrix C using the Householder reflectors returned by Cgeqrf (four combinations in total: left/right multiplication and whether to transpose), overwriting C in place.</td>
  </tr>
  <tr>
    <td>solver</td>
    <td><a href="./en/ccgels.md">ccgels</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Complex least squares solving. Factorizes with COMPLEX64 as the main precision and solves min ||A X - B||_F (m >= n). X is written to a separate output buffer, and B remains unchanged.</td>
  </tr>
  <tr>
    <td>solver</td>
    <td><a href="./en/ccgesv.md">ccgesv</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Solving a single-precision complex square linear system with LU factorization and same-precision iterative refinement. dA is unchanged on convergence; the pivot sequence and the iteration count are returned.</td>
  </tr>
  <tr>
    <td>solver</td>
    <td><a href="./en/sgetri.md">sgetri</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Inversion of a single-precision real matrix. The input is the factorized LU and pivots, and the inverse matrix is output in place; supports the 950PR Device API and workspace query.</td>
  </tr>
  <tr>
    <td>solver</td>
    <td><a href="./en/xtrtri.md">xtrtri</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core / Host CPU (by precision)</td>
    <td>Inverts upper or lower triangular matrices in place with a unit or non-unit diagonal.</td>
  </tr>
  <tr>
    <td>solver</td>
    <td><a href="./en/xhetrs.md">xhetrs</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core / Host CPU (by precision)</td>
    <td>Solves Hermitian indefinite systems with one or more right-hand sides using existing factors.</td>
  </tr>
  <tr>
    <td>solver</td>
    <td><a href="./en/cmatinv_batched.md">cmatinv_batched</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Direct batched inversion of raw complex small matrices, n≤32, 0≤batchSize≤10000000; Device pointer array and per-matrix status.</td>
  </tr>
  <tr>
    <td>solver</td>
    <td><a href="./en/cgetri_batched.md">cgetri_batched</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Batched inversion from the LU factors and pivots, supporting both small and large matrices; Device pointer array, separate output, and per-matrix status.</td>
  </tr>
  <tr>
    <td>solver</td>
    <td><a href="./en/syevj.md">syevj</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Single-precision real symmetric Jacobi eigensolver on Ascend 950 with optional eigenvectors.</td>
  </tr>
  <tr>
    <td>solver</td>
    <td><a href="./en/syevj_batched.md">syevj_batched</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Batched FP32 real symmetric Jacobi eigensolver on Ascend 950 with optional eigenvectors and per-matrix sorting.</td>
  </tr>
  <tr>
    <td>solver</td>
    <td><a href="./en/cheevj.md">cheevj</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core (A5), AI Core / Host CPU (legacy)</td>
    <td>FP32 complex Hermitian eigensolver with optional eigenvectors. Ascend 950 uses <a href="./en/dn_cheevj.md">aclsolverDnCheevj</a>.</td>
  </tr>
  <tr>
    <td>solver</td>
    <td><a href="./en/cheevj_batched.md">cheevj_batched</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Batched FP32 complex Hermitian eigensolver on Ascend 950 with optional eigenvectors and per-matrix status.</td>
  </tr>
  <tr>
    <td>solver</td>
    <td><a href="./en/sgetrs.md">sgetrs</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Solving a single-precision linear system. Solves the single-precision linear system AX = B using the LU factorization result.</td>
  </tr>
  <tr>
    <td>solver</td>
    <td><a href="./en/cgetrs.md">cgetrs</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Solving a complex linear system. Solves the complex linear system AX = B using the LU factorization result.</td>
  </tr>
  <tr>
    <td>solver</td>
    <td><a href="./en/cpotrf.md">cpotrf</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Cholesky factorization of a complex matrix. Computes the Cholesky factorization of the complex matrix A. Solves A = L * L^H or A = U^H * U as required, where L is a lower triangular matrix and U is an upper triangular matrix.</td>
  </tr>
  <tr>
    <td>solver</td>
    <td><a href="./en/cpotrs.md">cpotrs</a></td>
    <td>✓</td><td>✓</td><td>AI Core</td>
    <td>Solves a linear system using the complex Cholesky factor.</td>
  </tr>
  <tr>
    <td>solver</td>
    <td><a href="./en/cpotri.md">cpotri</a></td>
    <td>✓</td><td>✓</td><td>AI Core</td>
    <td>Uses the complex Cholesky factor to compute the selected triangle of the inverse of the original matrix in place.</td>
  </tr>
  <tr>
    <td>solver</td>
    <td><a href="./en/cpotrf_batched.md">cpotrf_batched</a></td>
    <td>✓</td><td>✓</td><td>AI Core</td>
    <td>Batched complex Cholesky factorization on an array of Device pointers.</td>
  </tr>
  <tr>
    <td>solver</td>
    <td><a href="./en/cpotrs_batched.md">cpotrs_batched</a></td>
    <td>✓</td><td>✓</td><td>AI Core</td>
    <td>Batched complex Cholesky solving on an array of Device pointers (nrhs=1).</td>
  </tr>
  <tr>
    <td>solver</td>
    <td><a href="./en/sgetri_batched.md">sgetri_batched</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Batched inversion of single-precision real matrices, with the LU factors and pivots as the input; 950PR Device column-major order, separate output, and per-matrix INFO.</td>
  </tr>
  <tr>
    <td>solver</td>
    <td><a href="./en/smatinv_batched.md">smatinv_batched</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Direct batched inversion of single-precision real small matrices, n≤32; 950PR Device column-major order, separate output, and per-matrix INFO.</td>
  </tr>
  <tr>
    <td>solver</td>
    <td><a href="./en/cholesky.md#single-precision-real-cholesky">cholesky (950)</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td><a href="./en/spotrf.md#ascend-950-api">Spotrf factorization</a>, <a href="./en/spotrs.md">Spotrs solving</a>, and <a href="./en/spotri.md">Spotri inversion</a> for single-precision real positive definite matrices, as well as <a href="./en/spotrf_batched.md">SpotrfBatched batched factorization</a> and <a href="./en/spotrs_batched.md">SpotrsBatched batched single-RHS solving</a>. The source code and tests share the cholesky directory.</td>
  </tr>
  <tr>
    <td>solver</td>
    <td><a href="./en/sorgqr.md">sorgqr</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Generates the first n columns of the orthogonal factor Q from the Householder representation output by Sgeqrf, Q = H(1) H(2) ... H(k).</td>
  </tr>
  <tr>
    <td>solver</td>
    <td><a href="./en/sorgtr.md">sorgtr</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Forms the single-precision orthogonal matrix Q in place from the reflectors returned by Ssytrd.</td>
  </tr>
  <tr>
    <td>solver</td>
    <td><a href="./en/sormqr.md">sormqr</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Multiplies matrix C by the orthogonal factor Q from the QR factorization, supporting six combinations in total (from left/right and whether to transpose). Q is given in the Householder representation and does not need to be explicitly expanded.</td>
  </tr>
  <tr>
    <td>solver</td>
    <td><a href="./en/xlarft.md">xlarft</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Constructs the triangular factor T of a block reflector from k elementary reflectors. I - V T V^T is the corresponding block reflector, supporting both FORWARD/BACKWARD orders.</td>
  </tr>
  <tr>
    <td>solver</td>
    <td><a href="./en/sgels.md">sgels</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Solving a single-precision real overdetermined least squares problem, min ||A X - B|| (m >= n), which internally uses QR factorization: after A = Q R, solves X = R^-1 (Q^T B)(1:n, :).</td>
  </tr>
</tbody></table>

Complex QR and least squares APIs (Ascend 950PR, AI Core):

| Operator Directory | API Document | Function |
| --- | --- | --- |
| `src/cgeqrf/arch35` | [Cgeqrf](en/cgeqrf.md) | COMPLEX64 QR factorization |
| `src/cungqr/arch35` | [Cungqr](en/cungqr.md) | Generates the explicit Q from Householder reflectors |
| `src/cunmqr/arch35` | [Cunmqr](en/cunmqr.md) | Left/right unitary transformations |
| `src/ccgels/arch35` | [CCgels](en/ccgels.md) | Square and overdetermined complex least squares |
| `src/ccgesv/arch35` | [CCgesv](en/ccgesv.md) | Complex square LU solving with iterative refinement |

## Operator APIs

ops-solver provides cuSolver-style C APIs, managing the context through a handle:

### Library Version APIs

| API | Description |
| --- | --- |
| [aclsolverGetProperty](en/get_property.md) | Queries one version component per call (`ACLSOLVER_MAJOR_VERSION`, `ACLSOLVER_MINOR_VERSION`, or `ACLSOLVER_PATCH_LEVEL`) without a handle or CANN context. |
| [aclsolverGetVersion](en/get_version.md) | Queries the encoded ops-solver version in one call without a handle. |

### Handle Management APIs
| API | Description |
|------|------|
| `aclsolverCreate` | Creates a solver handle (the output parameter must be a valid pointer, and `*handle` must be `nullptr` before the invocation). |
| `aclsolverDestroy` | Destroys the solver handle |
| `aclsolverSetStream` | Sets the computation stream |
| `aclsolverGetStream` | Obtains the computation stream |

### Deterministic Mode APIs

| API | Description |
|------|------|
| [`aclsolverDnSetDeterministicMode`](en/deterministic_mode.md) | Sets the deterministic mode of a handle; bitwise deterministic results are required by default. |
| [`aclsolverDnGetDeterministicMode`](en/deterministic_mode.md) | Queries the current deterministic mode of a handle. |

### Parameter and Logging APIs

| API | Description |
|------|------|
| [aclsolverDnCreateParams](en/create_params.md) | Creates the parameter object of the generic (X-prefixed) interfaces with the default algorithm for every routine; the output is overwritten and needs no initialization. |
| [aclsolverDnDestroyParams](en/destroy_params.md) | Destroys the parameter object; a pointer that was not created by `aclsolverDnCreateParams` or was already destroyed returns `ACLSOLVER_STATUS_INVALID_VALUE` without being accessed. |
| [aclsolverDnSetAdvOptions](en/set_adv_options.md) | Selects the algorithm of one routine in the parameter object; the accepted routine and algorithm combinations are described in the API page, and any other combination returns `ACLSOLVER_STATUS_INVALID_VALUE`. |
| [aclsolverDnLoggerSetCallback](en/logger_set_callback.md) | Sets the logging callback; `nullptr` removes the callback, after which log messages are written to a file or the standard output. |
| [aclsolverDnLoggerSetFile](en/logger_set_file.md) | Sets the log output file; the file is owned by the caller and must stay open until the log output is redirected or the process ends. |
| [aclsolverDnLoggerOpenFile](en/logger_open_file.md) | Opens the log output file at the given path; the file is owned by the library and closed when the log output is redirected or `aclsolverDnLoggerForceDisable` is called; empty strings, symbolic links and non-regular files are rejected. |
| [aclsolverDnLoggerSetLevel](en/logger_set_level.md) | Sets the maximum log level in the range from 0 to 5; the default is 0 (off). |
| [aclsolverDnLoggerSetMask](en/logger_set_mask.md) | Sets the log mask; the default is 0 (off). |
| [aclsolverDnLoggerForceDisable](en/logger_force_disable.md) | Disables logging for the entire run; later logging settings cannot enable it again; the logging callback is cleared and the file opened by the library is closed. |

Logging is off by default and can also be enabled before the process starts through the environment variables `ACLSOLVERDN_LOG_LEVEL` (level, 0 to 5), `ACLSOLVERDN_LOG_MASK` (mask) and `ACLSOLVERDN_LOG_FILE` (output path, in which the first "%i" is replaced with the process id). Messages appear only when both the level and the mask are valid; an invalid value leaves logging off, and log messages are written to the standard output when the specified file cannot be opened. A file specified through the environment variables is created readable and writable by the current user only; when the file already exists, messages are appended only if the file belongs to the current user and is a regular file, and symbolic links and other non-regular files are rejected. Settings made through the logging APIs take precedence over the environment variables, which are not read in a privileged process.

### Jacobi eigensolver parameters

These C APIs use a Host object of type `aclsolverSyevjInfo_t` and return `aclsolverStatus_t`. Serialize all uses of one object.

| API | Description |
|------|------|
| `aclsolverDnCreateSyevjInfo(&info)` | Initialize `info` to `NULL` before creating an independent parameter object. Allocation failure returns `ACLSOLVER_STATUS_ALLOC_FAILED`. |
| `aclsolverDnDestroySyevjInfo(info)` | Release the object. Reset the variable to `NULL` before reusing it for creation. |
| `aclsolverDnXsyevjSetTolerance(info, tolerance)` | Set the relative tolerance as a `double`. The default of zero selects machine accuracy for the computation type. |
| `aclsolverDnXsyevjSetMaxSweeps(info, maxSweeps)` | Set the positive sweep limit. The default is 100. |
| `aclsolverDnXsyevjSetSortEig(info, sortEig)` | For `SsyevjBatched` and `CheevjBatched`, zero disables sorting and any other value enables ascending order (the default). Single-matrix solves always sort in ascending order. |
| `aclsolverDnXsyevjGetResidual(handle, info, &residual)` | Return the Frobenius norm of the off-diagonal part at the end of the last single-matrix solve as a `double`. |
| `aclsolverDnXsyevjGetSweeps(handle, info, &executedSweeps)` | Return the number of sweeps performed by the last single-matrix solve as an `int`. |

Both queries take an `aclsolverHandle_t` and a Host output pointer. They return `ACLSOLVER_STATUS_INTERNAL_ERROR` before a result is available and `ACLSOLVER_STATUS_NOT_SUPPORTED` after a batched solve. Errors leave the output unchanged.
Both the single and batched forms of `aclsolverDnCheevj` and `aclsolverDnSsyevj` share these parameter APIs. The legacy `aclsolverCheevj` API takes no parameter object and leaves these results unchanged.

### Jacobi SVD Auxiliary APIs (Ascend950)

| API | Description |
|------|------|
| `aclsolverDnCreateGesvdjInfo` | Creates a host configuration object. Pass a valid output pointer and initialize `*info` to `nullptr` before the call. |
| `aclsolverDnDestroyGesvdjInfo` | Destroys the configuration object. Passing `nullptr` succeeds. |
| `aclsolverDnXgesvdjSetTolerance` | Sets the relative convergence tolerance for Jacobi SVD. The default is machine epsilon for the solver data type. |
| `aclsolverDnXgesvdjSetMaxSweeps` | Sets the maximum number of Jacobi sweeps. The default is 100. |
| `aclsolverDnXgesvdjSetSortEig` | Controls singular value sorting for batched solves. The default is descending order. Disabling sorting leaves the order unspecified. |
| `aclsolverDnXgesvdjGetResidual` | Returns the square root of the sum of squared magnitudes of the internal residual matrix entries from the last single-matrix solve. |
| `aclsolverDnXgesvdjGetSweeps` | Returns the actual number of sweeps in the last single-matrix solve. |

Both queries require a valid solver handle and a host output pointer. Before the first solve, they succeed and write zero. If the last solve was batched, they return `ACLSOLVER_STATUS_NOT_SUPPORTED` and leave the output unchanged.

### Operator Computation APIs

| API | Description |
|------|------|
| [aclsolverCgetrf_bufferSize](en/cgetrf.md) | LU workspace query. The Host outputs the number of complex elements |
| [aclsolverCgetrf](en/cgetrf.md) | LU factorization of a complex matrix, Device column-major order |
| [aclsolverCgetri_bufferSize](en/cgetri.md) | Inversion workspace query. The Host outputs the number of complex elements |
| [aclsolverCgetri](en/cgetri.md) | In-place inversion from the LU factors and pivots, Device column-major order |
| [aclsolverSgetrf_bufferSize](en/sgetrf.md) | Workspace query for single-matrix LU factorization, returning the number of FLOAT32 elements |
| [aclsolverSgetrf](en/sgetrf.md) | LU factorization of a single-precision real matrix, Device column-major order |
| [aclsolverDnXhetrf_bufferSize](en/xhetrf_buffer_size.md) | Queries Device and Host workspace sizes in bytes for Hermitian indefinite factorization. |
| [aclsolverDnXhetrf](en/xhetrf.md) | Factors complex Hermitian indefinite matrices with Bunch-Kaufman pivoting or with pivoting disabled. |
| [aclsolverDnXsytrf_bufferSize](en/xsytrf_buffer_size.md) | Queries Device and Host workspace sizes in bytes for symmetric indefinite factorization. |
| [aclsolverDnXsytrf](en/xsytrf.md) | Factors real or complex symmetric indefinite matrices with Bunch-Kaufman pivoting or with pivoting disabled. |
| [aclsolverDnXsytrs_bufferSize](en/xsytrs_buffer_size.md) | Queries Device and Host workspace sizes for solving real or complex symmetric indefinite systems. |
| [aclsolverDnXsytrs](en/xsytrs.md) | Solves real or complex symmetric indefinite systems with one or more right-hand sides using existing factors. |
| [`aclsolverSpotrf`](en/spotrf.md) | Single-precision Cholesky factorization. A2/A3 and Ascend 950 use different prototypes. For details, see the API description |
| [aclsolverSgeqrf](en/sgeqrf.md) | QR factorization of a single-precision matrix |
| [aclsolverSgeqrf_bufferSize](en/sgeqrf.md) | Workspace query for QR factorization of a single-precision matrix (number of FLOAT32 elements) |
| [aclsolverSorgqr](en/sorgqr.md) / [aclsolverSorgqr_bufferSize](en/sorgqr.md) | Explicitly generates the orthogonal matrix Q, and the workspace query |
| [aclsolverDnSorgtr_bufferSize](en/sorgtr_buffer_size.md) | Queries the Device workspace in FLOAT32 elements for aclsolverDnSorgtr. |
| [aclsolverDnSorgtr](en/sorgtr.md) | Forms the single-precision orthogonal matrix Q in place from the reflectors returned by Ssytrd. |
| [aclsolverSormqr](en/sormqr.md) / [aclsolverSormqr_bufferSize](en/sormqr.md) | Orthogonal transformation multiplication, and the workspace query |
| [aclsolverXlarft](en/xlarft.md) / [aclsolverXlarft_bufferSize](en/xlarft.md) | Generation of the triangular factor T of a block reflector, and the workspace query (in bytes) |
| [aclsolverSSgels](en/sgels.md) / [aclsolverSSgels_bufferSize](en/sgels.md) | Solving a single-precision linear least squares problem, and the workspace query (in bytes) |
| [aclsolverCgeqrf](en/cgeqrf.md) | QR factorization of a complex matrix on A2/A3 (seven-parameter C++ API) |
| [aclsolverSgetri_bufferSize](en/sgetri.md) | Workspace query for single-matrix inversion, returning the number of FLOAT32 elements |
| [aclsolverSgetri](en/sgetri.md) | Inversion of a single-precision real matrix, with the LU factors and pivots as the input |
| [aclsolverDnXtrtri_bufferSize](en/xtrtri_buffer_size.md) | Queries Device and Host workspace sizes in bytes for triangular inversion. |
| [aclsolverDnXtrtri](en/xtrtri.md) | Inverts upper or lower triangular matrices in place with a unit or non-unit diagonal. |
| [aclsolverDnXhetrs_bufferSize](en/xhetrs_buffer_size.md) | Queries Device and Host workspace sizes for solving Hermitian indefinite systems. |
| [aclsolverDnXhetrs](en/xhetrs.md) | Solves Hermitian indefinite systems with one or more right-hand sides using existing factors. |
| [aclsolverSgetriBatched](en/sgetri_batched.md) | Batched inversion of single-precision real matrices, with the LU factors and pivots as the input |
| [aclsolverSmatinvBatched](en/smatinv_batched.md) | Direct batched inversion of single-precision real small matrices, n≤32 |
| [aclsolverCmatinvBatched](en/cmatinv_batched.md) | Direct batched inversion of raw complex small matrices, n≤32, `0≤batchSize≤10000000`, Device pointer array |
| [aclsolverCgetriBatched](en/cgetri_batched.md) | Batched inversion from the LU factors and pivots, Device pointer array |
| [aclsolverDnSsyevj_bufferSize](en/syevj.md) | Query Device workspace in float elements |
| [aclsolverDnSsyevj](en/syevj.md) | Solve the real symmetric FP32 eigenproblem with optional eigenvectors |
| [aclsolverDnCheevj_bufferSize](en/dn_cheevj.md) | Query Device workspace in aclsolverFloatComplex elements |
| [aclsolverDnCheevj](en/dn_cheevj.md) | Solve an FP32 complex Hermitian eigenproblem on Ascend 950 with optional eigenvectors |
| [aclsolverDnSsyevjBatched_bufferSize](en/syevj_batched.md) | Query the total Device workspace for the batch in float elements |
| [aclsolverDnSsyevjBatched](en/syevj_batched.md) | Solve packed FP32 symmetric eigenproblems with optional eigenvectors and a status per matrix |
| [aclsolverDnCheevjBatched_bufferSize](en/cheevj_batched.md) | Query the total Device workspace in aclsolverFloatComplex elements |
| [aclsolverDnCheevjBatched](en/cheevj_batched.md) | Solve packed FP32 complex Hermitian eigenproblems with optional eigenvectors and per-matrix status |
| [aclsolverCheevj](en/cheevj.md) | Eigenvalue decomposition of a single-precision complex Hermitian matrix |
| [aclsolverDnSgesvdj_bufferSize](en/gesvdj.md) | Real Jacobi SVD workspace query in FLOAT32 elements (Ascend 950) |
| [aclsolverDnSgesvdj](en/gesvdj.md) | Real Jacobi SVD with jobz/econ, returning V (Ascend 950) |
| [aclsolverDnCgesvdj_bufferSize](en/gesvdj.md) | Complex Jacobi SVD workspace query in COMPLEX64 elements (Ascend 950) |
| [aclsolverDnCgesvdj](en/gesvdj.md) | Complex Jacobi SVD with descending real singular values, returning V (Ascend 950) |
| [aclsolverDnSgesvdjBatched_bufferSize](en/gesvdj_batched.md) | Total workspace query for real contiguous batched Jacobi SVD, m,n≤32 (Ascend 950) |
| [aclsolverDnSgesvdjBatched](en/gesvdj_batched.md) | Real contiguous batched Jacobi SVD with full U/V and per-matrix info (Ascend 950) |
| [aclsolverDnCgesvdjBatched_bufferSize](en/gesvdj_batched.md) | Total workspace query for complex contiguous batched Jacobi SVD, m,n≤32 (Ascend 950) |
| [aclsolverDnCgesvdjBatched](en/gesvdj_batched.md) | Complex contiguous batched Jacobi SVD with sortEig and per-matrix info (Ascend 950) |
| [aclsolverCgeqrf](en/cgeqrf.md) / [aclsolverCgeqrf_bufferSize](en/cgeqrf.md) | Complex QR factorization on 950, and the workspace query (C API) |
| [aclsolverCungqr](en/cungqr.md) / [aclsolverCungqr_bufferSize](en/cungqr.md) | Explicit Q construction, and the workspace query |
| [aclsolverDnCungtr_bufferSize](en/cungtr_buffer_size.md) | Queries the Device workspace in COMPLEX64 elements for aclsolverDnCungtr. |
| [aclsolverDnCungtr](en/cungtr.md) | Forms the single-precision unitary matrix Q in place from the reflectors returned by Chetrd. |
| [aclsolverCunmqr](en/cunmqr.md) / [aclsolverCunmqr_bufferSize](en/cunmqr.md) | Unitary transformation, and the workspace query |
| [aclsolverCCgels](en/ccgels.md) / [aclsolverCCgels_bufferSize](en/ccgels.md) | Complex least squares, and the workspace query |
| [aclsolverDnCCgesv](en/ccgesv.md) / [aclsolverDnCCgesv_bufferSize](en/ccgesv.md) | Solving a complex square linear system (LU factorization with iterative refinement), and the workspace query |
| [aclsolverSgetrs](en/sgetrs.md) | Solving a single-precision linear system |
| [aclsolverCgetrs](en/cgetrs.md) | Solving a complex linear system (C ABI, with aclFloatComplex as the complex parameter) |
| `aclsolverCpotrf` | Cholesky factorization of a complex matrix. A2/A3 (Host buffer contract returning `aclError`) and Ascend 950 (Device buffer contract returning `aclsolverStatus_t`) use different prototypes. For details, see the [API description](en/cpotrf.md) |

### Complex LU/Inversion API Migration

The preceding four complex computation APIs and two query APIs use the `aclsolverStatus_t`, `aclFloatComplex`, and Device column-major order conventions.
This is a breaking change: legacy Host callers need to modify memory management, invocation order, and return value checks, and recompile and relink.
For a single matrix, `Workspace`, pivots, and `devInfo` are on the Device; the query output `Lwork` is on the Host, in the unit of the number of complex elements.
Batched APIs use a Device pointer array and output `info` per matrix. They are no longer divided into two APIs by `n=32`. `CgetriBatched` consumes the LU factors, and `CmatinvBatched` consumes raw matrices and supports only `n≤32`.

For the complete steps, examples, and the merge notes related to the real API PR !116, see the [Migration Guide](./en/complex_solver_migration.md).
`Sgetrf`, `Sgetri`, the real batched inversion APIs and `aclsolverDnCheevj` use column-major Device buffers. The legacy `aclsolverCheevj` API still uses Host buffers. For details, see the migration guide.

### Single-Precision Complex Cholesky APIs (Ascend950)

| API | Description |
| --- | --- |
| [aclsolverCpotrf_bufferSize](en/cpotrf.md) | Queries the number of complex elements in the factorization workspace |
| [aclsolverCpotrf](en/cpotrf.md) | In-place Cholesky factorization |
| [aclsolverCpotrs](en/cpotrs.md) | The factor is read-only, and B is updated in place with the solution |
| [aclsolverCpotri_bufferSize](en/cpotri.md) | Queries the number of complex elements in the inversion workspace |
| [aclsolverCpotri](en/cpotri.md) | Updates the factor in place with the selected triangle of the inverse matrix |
| [aclsolverCpotrfBatched](en/cpotrf_batched.md) | Batched factorization with per-matrix info |
| [aclsolverCpotrsBatched](en/cpotrs_batched.md) | Batched solving with a single right-hand side, where info is a Device int array (capacity `max(1, batchSize)`, only the first slot is written) |

The preceding APIs use Device column-major order matrices. The mainline C++ `aclsolverCpotrf` overload uses Host row-major order matrices.
For complete parameters and usage constraints, see the [Cholesky API Description](en/cholesky.md) and the [Description of the Two Factorization APIs](en/cpotrf.md).

### Single-Precision Real Cholesky APIs (Ascend950)

| API | Description |
| --- | --- |
| [`aclsolverSpotrf`](en/spotrf.md#ascend-950-api) | Single-precision real Cholesky factorization in Device column-major order |
| [`aclsolverSpotrf_bufferSize`](en/spotrf.md#function-prototype) | Workspace element count query for Cholesky factorization |
| [`aclsolverSpotrs`](en/spotrs.md) | Solving based on the Cholesky factor, with the factor read-only |
| [`aclsolverSpotri_bufferSize`](en/spotri.md#function-prototype) | Workspace element count query for inversion based on the Cholesky factor |
| [`aclsolverSpotri`](en/spotri.md) | Outputs the specified triangle of the inverse matrix in place |
| [`aclsolverSpotrfBatched`](en/spotrf_batched.md) | Batched Cholesky factorization on a Device pointer array |
| [`aclsolverSpotrsBatched`](en/spotrs_batched.md) | Batched solving on a Device pointer array, supporting only a single RHS |

### IRS Parameter Management APIs (Ascend 950PR/950DT)

| API | Description |
| --- | --- |
| [`aclsolverDnIRSParamsCreate`](en/irs_params_create.md) | Create a parameter object with default values |
| [`aclsolverDnIRSParamsDestroy`](en/irs_params_destroy.md) | Release a parameter object |
| [`aclsolverDnIRSParamsSetSolverPrecisions`](en/irs_params_set_solver_precisions.md) | Set the main and lowest precisions before setting either convergence tolerance |
| [`aclsolverDnIRSParamsSetRefinementSolver`](en/irs_params_set_refinement_solver.md) | Select the refinement method |
| [`aclsolverDnIRSParamsSetTol`](en/irs_params_set_tol.md) | Set the outer convergence tolerance |
| [`aclsolverDnIRSParamsSetTolInner`](en/irs_params_set_tol_inner.md) | Set the inner convergence tolerance |
| [`aclsolverDnIRSParamsSetMaxIters`](en/irs_params_set_max_iters.md) | Set the total iteration limit |
| [`aclsolverDnIRSParamsSetMaxItersInner`](en/irs_params_set_max_iters_inner.md) | Set the inner iteration limit |
| [`aclsolverDnIRSParamsGetMaxIters`](en/irs_params_get_max_iters.md) | Read the total iteration limit |

### IRS Result Infos APIs (Ascend 950PR/950DT)

| API | Description |
| --- | --- |
| [`aclsolverDnIRSInfosCreate`](en/irs_infos.md) | Create an IRS result object with zero iteration counts and limit |
| [`aclsolverDnIRSInfosDestroy`](en/irs_infos.md) | Release an IRS result object |
| [`aclsolverDnIRSInfosGetNiters`](en/irs_infos.md) | Read the total iteration count |
| [`aclsolverDnIRSInfosGetOuterNiters`](en/irs_infos.md) | Read the outer iteration count |
| [`aclsolverDnIRSInfosGetMaxIters`](en/irs_infos.md) | Read the iteration limit of the solve |
| [`aclsolverDnIRSInfosRequestResidual`](en/irs_infos.md) | Request recording of the residual convergence history |
| [`aclsolverDnIRSInfosGetResidualHistory`](en/irs_infos.md) | Query the residual history pointer; invalid value before the request |

## Status Code Description

`aclsolverStatus_t` (`cann_ops_solver_common.h`) is the unified return status of the `aclsolverStatus_t`-series APIs:

| Status Code | Value | Meaning |
|--------|:--:|------|
| `ACLSOLVER_STATUS_SUCCESS` | 0 | Execution succeeds |
| `ACLSOLVER_STATUS_NOT_INITIALIZED` | 1 | The aclsolver library is not initialized |
| `ACLSOLVER_STATUS_ALLOC_FAILED` | 2 | Resource allocation fails |
| `ACLSOLVER_STATUS_INVALID_VALUE` | 3 | An unsupported value/invalid parameter is passed in |
| `ACLSOLVER_STATUS_MAPPING_ERROR` | 4 | Memory space access fails |
| `ACLSOLVER_STATUS_EXECUTION_FAILED` | 5 | Program execution fails (including kernel dispatch failure) |
| `ACLSOLVER_STATUS_INTERNAL_ERROR` | 6 | An internal operation of aclsolver fails |
| `ACLSOLVER_STATUS_NOT_SUPPORTED` | 7 | The function is not implemented/the shape exceeds the upper limit |
| `ACLSOLVER_STATUS_ARCH_MISMATCH` | 8 | Architecture mismatch (for example, a non-950 build invokes a 950-specific API) |
| `ACLSOLVER_STATUS_HANDLE_IS_NULLPTR` | 9 | The handle is a null pointer |
| `ACLSOLVER_STATUS_INVALID_ENUM` | 10 | An unsupported enum value is passed in |
| `ACLSOLVER_STATUS_UNKNOWN` | 11 | The backend returns an unsupported status code |
| `ACLSOLVER_STATUS_IRS_PARAMS_NOT_INITIALIZED` | 12 | Null IRS parameter object |
| `ACLSOLVER_STATUS_IRS_PARAMS_INVALID` | 13 | Invalid IRS parameter setting |
| `ACLSOLVER_STATUS_IRS_OUT_OF_RANGE` | 14 | The iterative refinement solve failed; `niter` reports the reason |
| `ACLSOLVER_STATUS_IRS_INFOS_NOT_INITIALIZED` | 15 | Null IRS result object |

> Note: Legacy APIs such as `aclsolverCheevj` and `aclsolverSgetrs`/`Cgetrs` return `aclError` (ACL error domain, such as `ACL_SUCCESS`/`ACL_ERROR_INVALID_PARAM`), which is a different domain from this table.

> **Development reference**: [AscendC UB Vector Primitive Alignment and Whole-Block Write Semantics (Verified on Real Ascend 950 Devices)](./en/ascendc_ub_primitive_alignment_arch35.md) — primitive behaviors that silently write corrupted data without warnings: 32B alignment silent relocation and whole-block writes.
