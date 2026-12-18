# Cgetrs

## Product Support

|Product             |  Supported  |
|:-------------------------|:----------:|
|  <term>Atlas 200I/500 A2 inference products</term>    |     ×    |
|  <term>Atlas inference products</term>    |     ×    |
|  <term>Atlas training products</term>    |     ×    |
|  <term>Atlas A3 training products/Atlas A3 inference products</term>   |     √    |
|  <term>Atlas A2 training products/Atlas A2 inference products</term>     |     √    |
|  <term>Ascend 950PR/Ascend 950DT</term>   |     ×    |


## Upstream and Downstream APIs

The packed LU factors of this API must be provided on the Host side (row-major order). **Platform note**: [Cgetrf LU factorization](cgetrf.md) is an Ascend 950-specific API (this API supports only Atlas A2/A3). For cross-platform use, copy the Device column-major output of Cgetrf to the Host and rearrange it into row-major order; for inversion, see [Cgetri](cgetri.md) (950 Device contract).

## Function Description

- API function\
    aclsolverCgetrs: solves a complex linear system using the LU factorization result.

- Computation formula

    When `trans` is 0:
    $$
    A \cdot X = B
    $$

    When `trans` is 1:
    $$
    A^T \cdot X = B
    $$

    When `trans` is 2:
    $$
    A^H \cdot X = B
    $$

    where $A$ in the formula is the $n \times n$ complex coefficient matrix before factorization, $X$ is the solution, and $B$ is the input right-hand side. In the invocation, pass the compactly stored LU factors to the `A` parameter, and pass the corresponding pivot indices to `ipiv`.

- Example \
    The input "A" is the matrix after LU factorization:
    ```
    [(4.0, 0.0), (3.0, 0.0), (2.0, 0.0), (1.0, 0.0)
     (0.75, 0.0), (1.75, 0.0), (1.5, 0.0), (1.25, 0.0)
     (0.5, 0.0), (0.8571429, 0.0), (1.7142857, 0.0), (1.4285714, 0.0)
     (0.25, 0.0), (0.7142857, 0.0), (0.8333333, 0.0), (1.6666667, 0.0)]
    ```

    The input "ipiv" is:
    ```
    [1, 2, 3, 4]
    ```

    The input "B" is:
    ```
    [(10.0, 0.0)
     (8.0, 0.0)
     (8.0, 0.0)
     (10.0, 0.0)]
    ```

    The input "trans" is: 0\
    The input "n" is: 4\
    The input "nrhs" is: 1\
    After invoking the "aclsolverCgetrs" operator, \
    the output "B" is the solving result:
    ```
    [(3.0, 0.0)
     (-1.0, 0.0)
     (-1.0, 0.0)
     (3.0, 0.0)]
    ```


## Function Prototype

- Function definition
    ```
    aclError aclsolverCgetrs(
        aclsolverHandle_t handle,
        const uint64_t trans,
        const int64_t n,
        const int64_t nrhs,
        aclFloatComplex *A,
        const int64_t lda,
        int32_t *ipiv,
        aclFloatComplex *B,
        const int64_t ldb,
        int32_t *info);
    ```

- Parameter description:
    <table>
    <tr>
        <td align="center">Parameter Name</td>
        <td align="center">Input/Output</td>
        <td align="center">Description</td>
    </tr>
    <tr>
        <td align="center">handle</td>
        <td align="center">Input</td>
        <td align="left">Solver handle, created through aclsolverCreate, and a non-null stream must first be bound through aclsolverSetStream (if not bound, ACL_ERROR_INVALID_PARAM is returned)</td>
    </tr>
    <tr>
        <td align="center">trans</td>
        <td align="center">Input</td>
        <td align="left">Matrix operation type.<br>0: solve A·X=B.<br>1: solve A<sup>T</sup>·X=B.<br>2: solve A<sup>H</sup>·X=B.</td>
    </tr>
    <tr>
        <td align="center">n</td>
        <td align="center">Input</td>
        <td align="left">Order of matrix A</td>
    </tr>
    <tr>
        <td align="center">nrhs</td>
        <td align="center">Input</td>
        <td align="left">Number of columns of the right-hand side matrix B</td>
    </tr>
    <tr>
        <td align="center">A</td>
        <td align="center">Input</td>
        <td align="left">The input is the packed LU factors stored in row-major order. Logical element A(r, c) is located at A[r * lda + c], in Host memory (the API internally performs the host-to-device transfer).<br>Only the COMPLEX64 data type is supported, the ND data format is supported, and the shape is [n, n]</td>
    </tr>
    <tr>
        <td align="center">lda</td>
        <td align="center">Input</td>
        <td align="left">The offset between the first elements of adjacent logical rows of A, in the unit of COMPLEX64 elements; lda >= n</td>
    </tr>
    <tr>
        <td align="center">ipiv</td>
        <td align="center">Input</td>
        <td align="left">Pivot information of the permutation matrix, output by aclsolverCgetrf, located in Host memory. Pivots are 1-based row numbers and their values must be in [1, n].<br>The int32_t data type is supported, the ND data format is supported, and the shape is [n, 1]</td>
    </tr>
    <tr>
        <td align="center">B</td>
        <td align="center">Input/Output</td>
        <td align="left">The input is the right-hand side matrix B, and the output is the solution matrix X, located in Host memory (the API writes the result back to B before returning).<br>Only the COMPLEX64 data type is supported, the ND data format is supported, and the shape is [n, nrhs] in row-major order; allocate at least n * ldb COMPLEX64 elements in Host memory</td>
    </tr>
    <tr>
        <td align="center">ldb</td>
        <td align="center">Input</td>
        <td align="left">The offset between the first elements of adjacent logical rows of B, in the unit of COMPLEX64 elements; ldb >= nrhs</td>
    </tr>
    <tr>
        <td align="center">info</td>
        <td align="center">Output</td>
        <td align="left">Solving result information, located in Host memory. 0 is written on successful completion, -4 is written when an ipiv element is out of range, and it is not modified when other parameters are rejected<br>The int32_t data type is supported</td>
    </tr>
    </table>

- Operator constraints:
  - The input matrix A must be the LU matrix after aclsolverCgetrf factorization.
  - ipiv must be the pivot information output by aclsolverCgetrf (1-based row numbers, values must be in [1, n], and invalid values are intercepted before device dispatch: ACL_ERROR_INVALID_PARAM is returned and info is set to -4).
  - Currently, only the COMPLEX64 data type is supported.
  - A, ipiv, B, and info are all in Host memory; the API internally transfers them to the Device for computation, and writes the solution X back to B before returning (different from the Device buffer contract of the other dense solver APIs in this repository. For details, see the contract comment of aclsolverCgetrs in the header file).
  - The value range of n is [1, 8192], and ACL_ERROR_INVALID_PARAM is returned when over the range.
  - The value range of nrhs is [1, 8192], and ACL_ERROR_INVALID_PARAM is returned when over the range.
  - lda >= n and lda - n <= 8191; ldb >= nrhs and ldb - nrhs <= 8191 (the kernel carries the row gap with a uint16_t byte count, and each element occupies 8 bytes in the interleaved real/imag layout of complex numbers); when nrhs > 4096, ldb - nrhs <= 4095 must be further satisfied.

- Invocation implementation

    Invokes the kernel function using the kernel invocation syntax <<<>>>.

## Return Values

| Return | Meaning |
| --- | --- |
| `ACL_SUCCESS` | The invocation succeeds; `info` is written as 0 |
| `ACL_ERROR_INVALID_PARAM` | The handle is not bound to a stream, or parameters such as handle, trans, n, nrhs, lda, ldb, `ipiv`, and `info` are invalid; `info = -4` is written when `ipiv` is out of range, and `info` is not modified when other parameters are rejected |
| `ACL_ERROR_RT_FEATURE_NOT_SUPPORT` | The device AI Core core count query is 0 (not supported by the current environment) |
| Other ACL runtime error codes | Passed through when underlying calls such as `aclrtMalloc` / `aclrtMemcpy` / `aclrtSynchronizeStream` fail |

## Invocation Example

- Complete code example: [aclsolverCgetrs linear system solving example](../../tests/cgetrs/cgetrs_test.cpp)
- Core invocation steps:

    ```
    #include <vector>
    #include <cstdio>
    #include "acl/acl.h"
    #include "cann_ops_solver.h"

    #define CHECK_RET(cond, return_expr) \
        do {                            \
            if (!(cond)) {              \
                return_expr;            \
            }                           \
        } while (0)

    #define LOG_PRINT(message, ...) \
        std::printf(message, ##__VA_ARGS__)

    int32_t main()
    {
        // Fixed usage. ACL initialization
        int32_t deviceId = 0;
        aclrtStream stream = nullptr;
        aclInit(nullptr);
        aclrtSetDevice(deviceId);
        aclrtCreateStream(&stream);

        // Create the solver handle and set the stream
        aclsolverHandle_t handle = nullptr;
        aclsolverCreate(&handle);
        aclsolverSetStream(handle, stream);

        // Construct the input data
        int64_t n = 2;
        int64_t nrhs = 1;
        // The formal parameter is the C-compatible aclFloatComplex (two consecutive float32 values, layout-equivalent to std::complex<float>)
        size_t aMatrixFileSize = n * n * sizeof(aclFloatComplex);
        size_t bMatrixFileSize = n * nrhs * sizeof(aclFloatComplex);

        aclFloatComplex* A;
        aclFloatComplex* B;
        aclrtMallocHost((void**)(&A), aMatrixFileSize);
        aclrtMallocHost((void**)(&B), bMatrixFileSize);

        // Compact LU factors in Host row-major order and the corresponding right-hand side.
        A[0] = {4.0f, 0.0f};
        A[1] = {5.0f, 0.0f};
        A[2] = {0.25f, 0.0f};
        A[3] = {0.75f, 1.0f};
        B[0] = {5.0f, 2.0f};
        B[1] = {14.0f, 0.0f};

        int32_t *ipiv = new int32_t[n]{2, 2};  // 1-based pivots, swapping rows 1 and 2.
        int32_t infoVal = 0;
        int32_t *info = &infoVal;

        // Invoke aclsolverCgetrs
        auto ret = aclsolverCgetrs(handle, 0, n, nrhs, A, n, ipiv, B, nrhs, info);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclsolverCgetrs failed. ERROR: %d\n", ret); return ret);

        // B[0] = {1, 0}, B[1] = {2, 0}.

        // Release resources
        delete[] ipiv;
        aclrtFreeHost(A);
        aclrtFreeHost(B);
        aclsolverDestroy(handle);
        aclrtDestroyStream(stream);
        aclrtResetDevice(deviceId);
        aclFinalize();

        return 0;
    }
    ```
