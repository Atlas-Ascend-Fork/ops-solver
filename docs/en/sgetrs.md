# Sgetrs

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

The input of Sgetrs is the Host row-major LU factors and the corresponding pivots. The in-repo Sgetrs samples run on Atlas A2/A3, while the samples of [Sgetrf](sgetrf.md) and [Sgetri](sgetri.md) are verified on Ascend 950, and the three do not have a sample flow on the same device model. On A2/A3, you can prepare the compact LU factors and the corresponding 1-based row swap indices that conform to the API convention on the Host side by yourself. When importing the Sgetrf result from a verified 950 environment, first retrieve the factors and pivots, and then rearrange the factors into Host row-major order by `luHost[r * ldaHost + c] = luColumnMajor[c * ldaDevice + r]`.

## Function Description

- API function\
    aclsolverSgetrs: solves a real linear system using the LU factorization result.

- Computation formula

    When `trans` is 0:
    $$
    A \cdot X = B
    $$

    When `trans` is 1:
    $$
    A^T \cdot X = B
    $$

    where $A$ in the formula is the real coefficient matrix of order $n \times n$ before factorization, $X$ is the solution, and $B$ is the input right-hand side. In the invocation, pass the compactly stored LU factors to the `A` parameter, and pass the corresponding pivot indices to `ipiv`.

- Example \
    The input "A" is the matrix after LU factorization:
    ```
    [4.0, 3.0, 2.0, 1.0
     0.75, 1.75, 1.5, 1.25
     0.5, 0.4286, 2.0, 2.0
     0.25, 0.2857, 0.5, 2.0]
    ```

    The input "ipiv" is:
    ```
    [1, 2, 3, 4]
    ```

    The input "B" is:
    ```
    [10.0
      8.0
      8.0
     10.0]
    ```

    The input "trans" is: 0\
    The input "n" is: 4\
    The input "nrhs" is: 1\
    After invoking the "aclsolverSgetrs" operator, \
    the output "B" is the solving result:
    ```
    [ 2.9107
      -0.4821
      -1.5893
      2.9821]
    ```


## Function Prototype

- Function definition
    ```
    aclError aclsolverSgetrs(
        aclsolverHandle_t handle,
        const uint64_t trans,
        const int64_t n,
        const int64_t nrhs,
        float *A,
        const int64_t lda,
        int32_t *ipiv,
        float *B,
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
        <td align="left">Solver handle, created through aclsolverCreate</td>
    </tr>
    <tr>
        <td align="center">trans</td>
        <td align="center">Input</td>
        <td align="left">Matrix operation type.<br>0: solve A·X=B.<br>1: solve A<sup>T</sup>·X=B.</td>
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
        <td align="left">The input is the packed LU factors stored in row-major order. Logical element A(r, c) is located at A[r * lda + c], in Host memory (the API internally performs the host-to-device transfer).<br>Only the FLOAT32 data type is supported, the ND data format is supported, and the shape is [n, n]</td>
    </tr>
    <tr>
        <td align="center">lda</td>
        <td align="center">Input</td>
        <td align="left">The offset between the first elements of adjacent logical rows of A, counted in FLOAT32 elements; lda >= n</td>
    </tr>
    <tr>
        <td align="center">ipiv</td>
        <td align="center">Input</td>
        <td align="left">The row swap indices corresponding to the compact LU factors, located in Host memory. Use 1-based row numbers, with values in [1, n].<br>The int32_t data type is supported, the ND data format is supported, and the shape is [n, 1]</td>
    </tr>
    <tr>
        <td align="center">B</td>
        <td align="center">Input/Output</td>
        <td align="left">The input is the right-hand side matrix B stored in row-major order, and the output is the solution matrix X; logical element B(r, c) is located at B[r * ldb + c]. Located in Host memory (the API writes the result back to B before returning).<br>Only the FLOAT32 data type is supported, the ND data format is supported, and the shape is [n, nrhs]; allocate at least n * ldb FLOAT32 elements in Host memory</td>
    </tr>
    <tr>
        <td align="center">ldb</td>
        <td align="center">Input</td>
        <td align="left">The offset between the first elements of adjacent logical rows of B, counted in FLOAT32 elements; ldb >= nrhs</td>
    </tr>
    <tr>
        <td align="center">info</td>
        <td align="center">Output</td>
        <td align="left">Solving result information, located in Host memory. 0 is written on successful completion, -4 is written when an ipiv element is out of range, and it is not modified when other parameters are rejected<br>The int32_t data type is supported</td>
    </tr>
    </table>

- Operator constraints:
  - The input matrix A must be the packed LU factors obtained from aclsolverSgetrf factorization, and must be passed in row-major order: A(r, c) is located at A[r * lda + c]. aclsolverSgetrf outputs Device column-major factors; when reusing that result, first copy it to the Host, and then rearrange it into row-major order by logical coordinates (A_sgetrs[r * lda + c] = A_sgetrf[c * lda_rf + r]); the column-major buffer must not be passed in directly.
  - ipiv must be the pivot indices corresponding to the input LU factors (1-based row numbers, values must be in [1, n], and invalid values are intercepted before device dispatch: ACL_ERROR_INVALID_PARAM is returned and info is set to -4).
  - Currently, only the FLOAT32 data type is supported.
  - A, ipiv, B, and info are all in Host memory; the API internally transfers them to the Device for computation, and writes the solution X back to B before returning (different from the Device buffer contract of the other dense solver APIs in this repository. For details, see the contract comment of aclsolverSgetrs in the header file).
  - The value ranges of n and nrhs are both [1, 8192], and ACL_ERROR_INVALID_PARAM is returned when over the range.
  - lda >= n and lda - n <= 16383; ldb >= nrhs and ldb - nrhs <= 16383 (the kernel carries the row gap with a uint16_t byte count).

- Invocation implementation

    Invokes the kernel function using the kernel invocation syntax <<<>>>.

## Return Values

| Return | Meaning |
| --- | --- |
| `ACL_SUCCESS` | The invocation succeeds; `info` is written as 0 |
| `ACL_ERROR_INVALID_PARAM` | Parameters such as handle, trans, n, nrhs, lda, ldb, `ipiv`, or `info` are invalid; an out-of-range `ipiv` entry sets `info` to -4. Other invalid arguments leave `info` unchanged |
| `ACL_ERROR_RT_FEATURE_NOT_SUPPORT` | The device AI Core core count query is 0 (not supported by the current environment) |
| Other error codes | Errors from stream queries and runtime calls such as `aclrtMalloc`, `aclrtMemcpy` and `aclrtSynchronizeStream` are propagated. |

## Invocation Example

- Complete code example: [aclsolverSgetrs linear system solving example](../../tests/sgetrs/sgetrs_test.cpp)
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
        size_t aMatrixFileSize = n * n * sizeof(float);
        size_t bMatrixFileSize = n * nrhs * sizeof(float);

        float* A;
        float* B;
        aclrtMallocHost((void**)(&A), aMatrixFileSize);
        aclrtMallocHost((void**)(&B), bMatrixFileSize);

        // Compact LU factors in Host row-major order and the corresponding right-hand side.
        A[0] = 4.0f;
        A[1] = 5.0f;
        A[2] = 0.25f;
        A[3] = 0.75f;
        B[0] = 5.0f;
        B[1] = 14.0f;

        int32_t *ipiv = new int32_t[n]{2, 2};  // 1-based pivots, swapping rows 1 and 2.
        int32_t infoVal = 0;
        int32_t *info = &infoVal;

        // Invoke aclsolverSgetrs
        auto ret = aclsolverSgetrs(handle, 0, n, nrhs, A, n, ipiv, B, nrhs, info);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclsolverSgetrs failed. ERROR: %d\n", ret); return ret);

        // B[0] = 1, B[1] = 2.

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
