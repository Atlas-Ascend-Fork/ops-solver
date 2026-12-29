# DnXhetrf

## Product Support

| **Product**                                             | **Supported** |
| :------------------------------------------------------ | :-----------: |
| Atlas 200I/500 A2 inference products                     |       ×       |
| Atlas inference products                                |       ×       |
| Atlas training products                                 |       ×       |
| Atlas A3 training products/Atlas A3 inference products   |       ×       |
| Atlas A2 training products/Atlas A2 inference products   |       ×       |
| Ascend 950PR/Ascend 950DT                               |       √       |

## Upstream and Downstream APIs

Call [aclsolverDnXhetrf_bufferSize](xhetrf_buffer_size.md) to obtain the Device and Host workspace sizes in bytes. Allocate each workspace according to the query result.

## Function Description

Factors an $n \times n$ Hermitian indefinite matrix $A$ in place. Supplying `ipiv` selects Bunch-Kaufman diagonal pivoting. The permutation matrix $P$ represents the pivot exchanges. The block diagonal matrix $D$ has $1 \times 1$ or $2 \times 2$ blocks.

$$
P A P^{T} = \begin{cases}
L D L^{H}, & \mathrm{LOWER}, \\
U D U^{H}, & \mathrm{UPPER}.
\end{cases}
$$

The factors $L$ and $U$ are unit lower and unit upper triangular, respectively. The matrix satisfies $A=A^H$, where $H$ denotes conjugate transpose. Only the real part of each diagonal entry is used. Its output imaginary part is zero.

The diagonal of the selected triangle stores the diagonal of $D$. Each two-by-two block also occupies the corresponding entry next to the diagonal. The remaining entries in the triangle store the multipliers. The opposite triangle and column padding stay unchanged.

## Function Prototype

**Function definition**

```c
aclsolverStatus_t aclsolverDnXhetrf(
    aclsolverHandle_t handle,
    aclsolverParams_t params,
    aclsolverFillMode_t uplo,
    int64_t n,
    aclsolverDataType_t dataTypeA,
    void* A,
    int64_t lda,
    int64_t* ipiv,
    aclsolverDataType_t computeType,
    void* bufferOnDevice,
    size_t workspaceInBytesOnDevice,
    void* bufferOnHost,
    size_t workspaceInBytesOnHost,
    int* info);
```

See [cann_ops_solver.h](../../include/cann_ops_solver.h) for the declaration and [cann_ops_solver_common.h](../../include/cann_ops_solver_common.h) for the types.

**Parameter description**

| Parameter | Direction | Description |
| --- | --- | --- |
| `handle` | Input | Solver handle created by `aclsolverCreate`. |
| `params` | Input | Pass `nullptr` for the default settings or a live object created by [aclsolverDnCreateParams](create_params.md). |
| `uplo` | Input | `ACLSOLVER_FILL_MODE_LOWER` selects the lower triangle. `ACLSOLVER_FILL_MODE_UPPER` selects the upper triangle. |
| `n` | Input | Matrix order, `0 <= n <= INT_MAX`. |
| `dataTypeA` | Input | Element type of `A`. See the two supported types below. |
| `A` | Input/output | Column-major Device matrix with at least `lda * n` elements. The result overwrites the selected triangle. |
| `lda` | Input | Stride between consecutive columns in elements. Requires `lda >= max(1, n)`. |
| `ipiv` | Output | Device array of at least `n` values of type `int64_t`. Passing `nullptr` disables pivoting and may reduce numerical stability. |
| `computeType` | Input | Computation type. Must match `dataTypeA`. |
| `bufferOnDevice` | Input/output | Device workspace. Pass `nullptr` if the query returns zero bytes. |
| `workspaceInBytesOnDevice` | Input | Capacity of the Device workspace in bytes. Must cover the queried size. |
| `bufferOnHost` | Input/output | Host workspace. Pass `nullptr` if the query returns zero bytes. |
| `workspaceInBytesOnHost` | Input | Capacity of the Host workspace in bytes. Must cover the queried size. |
| `info` | Output | Device pointer to one `int` for the numerical status. |

**Operator constraints**

| `dataTypeA` | Element layout | Bytes per element |
| --- | --- | --- |
| `ACLSOLVER_C_32F` | FP32 real part followed by FP32 imaginary part | 8 |
| `ACLSOLVER_C_64F` | FP64 real part followed by FP64 imaginary part | 16 |

For `n = 0`, `A`, `ipiv`, and the workspaces may be null. A writable Device `info` is still required and receives zero on success.

Use non-overlapping buffers. Align the matrix to the size of one real component, 4 bytes for FP32 or 8 bytes for FP64. Align `ipiv` and the Host workspace to 8 bytes and `info` to 4 bytes.

**Pivot indices**

The indices below are one-based. In C and C++, `ipiv(i)` denotes `ipiv[i - 1]`. Without pivoting, all blocks are one-by-one.

| Pivot entry | Diagonal block and interchange |
| --- | --- |
| `ipiv(i) = k > 0` | One-by-one block. Interchange rows and columns `i` and `k`. |
| Lower, `ipiv(i) = ipiv(i+1) = -k < 0` | Two-by-two block at `i` and `i+1`. Interchange rows and columns `i+1` and `k`. |
| Upper, `ipiv(i-1) = ipiv(i) = -k < 0` | Two-by-two block at `i-1` and `i`. Interchange rows and columns `i-1` and `k`. |

**Invocation implementation**

Bind a non-null stream to `handle` with `aclsolverSetStream` before calling the routine.

Complex FP32 operations run asynchronously on the AI Core. Synchronize the stream before reading results or releasing buffers. Complex FP64 operations synchronize the stream, compute in double precision using Host workspace, and copy results back to the Device.

## Return Values

| `aclsolverStatus_t` | Description |
| --- | --- |
| `ACLSOLVER_STATUS_SUCCESS` | The API call succeeded. |
| `ACLSOLVER_STATUS_HANDLE_IS_NULLPTR` | `handle` is null. |
| `ACLSOLVER_STATUS_INVALID_VALUE` | Missing stream or invalid parameter object, triangle, dimensions, pointer, or workspace. |
| `ACLSOLVER_STATUS_NOT_SUPPORTED` | Unsupported matrix element type or mismatched computation type. |
| `ACLSOLVER_STATUS_ARCH_MISMATCH` | Unsupported device. |
| `ACLSOLVER_STATUS_NOT_INITIALIZED` | The runtime has not been initialized. |
| `ACLSOLVER_STATUS_EXECUTION_FAILED` | Task execution, stream synchronization, or data transfer failed. |

Check the API return value first. After a successful call, inspect `info` on the Device to determine whether factorization succeeded. A null handle, missing stream or invalid `info` address prevents writing `info`.

| `info` | Meaning |
| --- | --- |
| `0` | Factorization succeeded. |
| `i > 0` | The factorization encountered a zero pivot at `D(i,i)`, using one-based indices. |
| `-i < 0` | When `info` can be written, an argument error identifies position `i`. Count arguments from 1 after `handle`. |

## Invocation Example

The example uses default parameters and lower triangular storage. The pointers `a`, `pivots`, and `info` refer to Device memory. FP32 factorization requires zero workspace bytes. For the column-major input `[(0,0), (0,1), (0,-1), (0,0)]`, synchronization yields `info = 0` and `pivots = [-2, -2]`, identifying a single two-by-two block.

```cpp
#include "cann_ops_solver.h"

aclsolverStatus_t FactorLower(aclsolverHandle_t handle, void* a, int64_t* pivots, int* info)
{
    return aclsolverDnXhetrf(handle, nullptr, ACLSOLVER_FILL_MODE_LOWER, 2, ACLSOLVER_C_32F,
                            a, 2, pivots, ACLSOLVER_C_32F, nullptr, 0, nullptr, 0, info);
}
```
