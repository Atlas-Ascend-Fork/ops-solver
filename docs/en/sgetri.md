# Sgetri

## Product Support

|Product             |  Supported  |
|:-------------------------|:----------:|
|  <term>Atlas 200I/500 A2 inference products</term>    |     ×    |
|  <term>Atlas inference products</term>    |     ×    |
|  <term>Atlas training products</term>    |     ×    |
|  <term>Atlas A3 training products/Atlas A3 inference products</term>   | To be verified |
|  <term>Atlas A2 training products/Atlas A2 inference products</term>     | To be verified |
|  <term>Ascend 950PR</term>   |     √    |
|  <term>Ascend 950DT</term>   |  To be verified  |


Note: "Atlas training products" in the table refers to historical training products of the pre-A2 generation; the support status of Atlas A2 training/inference products (including 910B) is marked separately.

This real Device API completed self-verification on Ascend 950PR and the matching CANN 9.0.0 environment listed in the repository README; the other products marked "To be verified" still require regression on the corresponding platforms.

<term>Ascend 950DT</term> of the same architecture reuses the same arch35 code (with the same mechanism as real operators such as sgels/sgeqrf); "To be verified" in the table only means the lack of measured regression records on that platform, not that the code is not adapted.

## Upstream and Downstream APIs

The input factors come from the [Sgetrf LU factorization](sgetrf.md) (the Device column-major packed LU can be directly reused); for solving based on the factors, see [Sgetrs](sgetrs.md) (Atlas A2/A3 samples, and the LU factors must be rearranged into Host row-major order for cross-environment use).

## Function Description

- API function\
    aclsolverSgetri: uses the LU produced by Sgetrf and the corresponding pivots to compute the inverse matrix of the original real matrix.

- Computation formula
    $$
    C A_{\mathrm{original}} = I
    $$
    where $A_{\mathrm{original}}$ is the original non-singular real square matrix of order $n \times n$, $C$ is the output inverse matrix, and $I$ is the identity matrix of order $n$.

- Example \
    The original matrix "A_original" is:
    ```
    [4.0, 3.0, 2.0, 1.0
     3.0, 4.0, 3.0, 2.0
     2.0, 3.0, 4.0, 3.0
     1.0, 2.0, 3.0, 4.0]
    ```
    First obtain the packed LU by Sgetrf:
    ```text
    [4,    3,         2,         1
     0.75, 1.75,      1.5,       1.25
     0.5,  0.8571429, 1.7142857, 1.4285714
     0.25, 0.7142857, 0.8333333, 1.6666667]
    ```
    The pivots are [1,2,3,4]. Pass the LU factors and pivots as the Sgetri input, and the input "n" is: 4.\
    After invoking the "aclsolverSgetri" operator, \
    the output "A" is:
    ```
    [0.6, -0.5, 0, 0.1
     -0.5, 1, -0.5, 0
     0, -0.5, 1, -0.5
     0.1, 0, -0.5, 0.6]
    ```

## Function Prototype

- Function definition

    The public header file is `cann_ops_solver.h`.

    ```cpp
    aclsolverStatus_t aclsolverSgetri_bufferSize(
        aclsolverHandle_t handle, int n, float *A, int lda, int *Lwork);

    aclsolverStatus_t aclsolverSgetri(
        aclsolverHandle_t handle, int n, float *A, int lda, int *devIpiv,
        float *Workspace, int Lwork, int *devInfo);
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
        <td align="left">Solver handle, created through aclsolverCreate, with the stream set through aclsolverSetStream</td>
    </tr>
    <tr>
        <td align="center">n</td>
        <td align="center">Input</td>
        <td align="left">The numbers of rows and columns of the square matrix, 0≤n≤4096; when n exceeds the limit, both entries return ACLSOLVER_STATUS_INVALID_VALUE, and the execution entry sets devInfo=-1</td>
    </tr>
    <tr>
        <td align="center">A</td>
        <td align="center">Input/Output</td>
        <td align="left">Device FLOAT32, with the logical shape [n,n]; the input is the packed LU produced by Sgetrf, and the output is the inverse of the original matrix; column-major A[c*lda+r], allocated with at least lda*n elements. When n=0, A can be nullptr and is not accessed</td>
    </tr>
    <tr>
        <td align="center">lda</td>
        <td align="center">Input</td>
        <td align="left">The stride between the start elements of two adjacent columns, counted in FLOAT32 elements, lda≥max(1,n); when n&gt;32, lda-n≤16383 is also required. Both entries return ACLSOLVER_STATUS_INVALID_VALUE on violation; the execution entry sets writable devInfo to -3</td>
    </tr>
    <tr>
        <td align="center">devIpiv</td>
        <td align="center">Input</td>
        <td align="left">Device INT32, 1-based row swap indices; nullptr indicates no pivoting, with a length of n and corresponding to the input LU. When n=0, devIpiv can be nullptr and is not accessed</td>
    </tr>
    <tr>
        <td align="center">Workspace</td>
        <td align="center">Input/Temporary</td>
        <td align="left">Device FLOAT32 workspace, which must not overlap with A, pivots, or INFO; the capacity is at least the Lwork elements returned by bufferSize. When n=0, Workspace can be nullptr and is not accessed</td>
    </tr>
    <tr>
        <td align="center">Lwork</td>
        <td align="center">Query output/computation input</td>
        <td align="left">bufferSize writes a Host int; the computation API receives the number of workspace elements by value, in the unit of FLOAT32 elements; when n=0, the query returns 0, and Lwork=0 suffices for the computation API</td>
    </tr>
    <tr>
        <td align="center">devInfo</td>
        <td align="center">Output</td>
        <td align="left">Device INT32, with a length of 1; 0 for success, and a positive value k indicates the first U(k,k)=0. Parameter errors are filled with -i when it is safe to write back, and the numbering does not count handle. It cannot be nullptr (if null, ACLSOLVER_STATUS_INVALID_VALUE is returned: the parameter validation of InverseArgument returns parameter number 7 because devInfo is not a Device pointer, sgetri_host.cpp:61; CheckSingle is executed only when devInfo is non-null)</td>
    </tr>
    </table>

- Operator constraints:

  - The input must be the LU output by Sgetrf and the corresponding pivots; the devInfo of the preceding factorization should be 0.
  - When devIpiv is nullptr, the input is interpreted as LU without pivoting; the k-th item of non-null pivots must be in [k+1,n].
  - First invoke aclsolverSgetri_bufferSize; Lwork is counted in FLOAT32 elements, the query output is on the Host, and the workspace is on the Device.
  - For the aclsolverSgetri_bufferSize query with n>0, nullptr can be passed for A and the matrix content is not read; if a non-null A is passed, A must be located on the Device.
  - n=0 is an empty problem that does not access matrices: A, devIpiv, and Workspace can be nullptr, and Lwork=0 suffices; lda≥1 must still be satisfied, devInfo must be a valid Device INT32, and the API writes devInfo=0.
  - Valid matrix elements must be finite FLOAT32 numbers. A, pivots, and INFO must satisfy the alignment and capacity requirements of their respective types.
  - The execution entry checks the non-empty ranges used by A, Workspace, devIpiv, and devInfo for pairwise overlap: any conflict returns ACLSOLVER_STATUS_INVALID_VALUE; a conflict involving devInfo does not write to devInfo, and other conflicts write -i into devInfo when it is safe to write back, where i is the argument number of the conflicting buffer.
  - INFO is a Device output; the return code reports the parameter, resource, or execution status. Synchronize the stream associated with the handle before reading INFO and numerical results, and check both the return code and INFO.
  - Some Device metadata and finite value validation synchronize the caller's stream; matrix numerical computation is executed on AI Core.
  - Inputs, outputs, pivots, pointer arrays, and workspace remain valid until computation completes; repeated serial invocations with the same input on the same stream remain bit-wise consistent.

- Invocation implementation

    The Host completes parameter validation and launches the Ascend C kernel function on the stream associated with the handle; the query API only returns the required workspace capacity.

- Return value

    Successful submission returns `ACLSOLVER_STATUS_SUCCESS`; a null handle returns `ACLSOLVER_STATUS_HANDLE_IS_NULLPTR`, invalid parameters return `ACLSOLVER_STATUS_INVALID_VALUE`, and kernel dispatch or execution failure returns `ACLSOLVER_STATUS_EXECUTION_FAILED`. Resource or runtime failures return the corresponding `aclsolverStatus_t`. For the status definitions, see [cann_ops_solver_common.h](../../include/cann_ops_solver_common.h).

## Invocation Example

- Complete code example: [Sgetri basic test](../../tests/sgetri/sgetri_test.cpp); for build and test instructions, see [tests/sgetri](../../tests/sgetri/README_en.md).

- Core invocation steps:

    The caller first completes ACL initialization, device selection, and handle/stream creation. The following function sets the stream associated with the handle, allocates Device resources, invokes the public APIs, and returns the result; after the function returns, the caller destroys the handle and stream.

    ```cpp
    #include <algorithm>
    #include <stdexcept>
    #include <vector>
    #include "acl/acl.h"
    #include "cann_ops_solver.h"

    static void Require(bool value)
    {
        if (!value)
        {
            throw std::runtime_error("solver example failed");
        }
    }

    // Synchronize before releasing Device memory used by the supplied stream.
    struct DeviceBuffer
    {
        void *data = nullptr;
        aclrtStream stream;
        DeviceBuffer(size_t bytes, aclrtStream s) : stream(s)
        {
            Require(aclrtMalloc(&data, bytes, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS);
        }
        ~DeviceBuffer()
        {
            if (data != nullptr && aclrtSynchronizeStream(stream) == ACL_SUCCESS)
            {
                aclrtFree(data);
            }
        }
        DeviceBuffer(const DeviceBuffer &) = delete;
        DeviceBuffer &operator=(const DeviceBuffer &) = delete;
        template <typename T> T *As() { return static_cast<T *>(data); }
    };

    // The caller initializes ACL, selects a device, creates handle/stream,
    // and destroys them after this function returns.
    std::vector<float> SgetriExample(aclsolverHandle_t handle, aclrtStream stream)
    {
        Require(aclsolverSetStream(handle, stream) == ACLSOLVER_STATUS_SUCCESS);
        const int n = 4, lda = n;
        // Column-major input for the matrix in the example above.
        std::vector<float> hostA = {4, 3, 2, 1, 3, 4, 3, 2,
                                    2, 3, 4, 3, 1, 2, 3, 4};
        int inverseWork = 0;
        Require(aclsolverSgetri_bufferSize(handle, n, nullptr, lda, &inverseWork)
                == ACLSOLVER_STATUS_SUCCESS);
        const size_t bytes = hostA.size() * sizeof(float);
        DeviceBuffer a(bytes, stream), piv(n * sizeof(int), stream), info(sizeof(int), stream);
        Require(aclrtMemcpy(a.data, bytes, hostA.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS);
        int factorWork = 0;
        Require(aclsolverSgetrf_bufferSize(handle, n, n, a.As<float>(), lda, &factorWork)
                == ACLSOLVER_STATUS_SUCCESS);
        factorWork = std::max(factorWork, inverseWork);
        DeviceBuffer workspace(static_cast<size_t>(factorWork) * sizeof(float), stream);
        Require(aclsolverSgetrf(handle, n, n, a.As<float>(), lda, workspace.As<float>(),
                               piv.As<int>(), info.As<int>()) == ACLSOLVER_STATUS_SUCCESS);
        Require(aclrtSynchronizeStream(stream) == ACL_SUCCESS);
        int hostInfo = -1;
        Require(aclrtMemcpy(&hostInfo, sizeof(hostInfo), info.data, sizeof(hostInfo),
                            ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS);
        Require(hostInfo == 0);

        // a now contains packed LU, with the matching Device pivots.
        Require(aclsolverSgetri(handle, n, a.As<float>(), lda, piv.As<int>(),
                               workspace.As<float>(), factorWork, info.As<int>())
                == ACLSOLVER_STATUS_SUCCESS);
        Require(aclrtSynchronizeStream(stream) == ACL_SUCCESS);
        Require(aclrtMemcpy(&hostInfo, sizeof(hostInfo), info.data, sizeof(hostInfo),
                            ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS);
        Require(hostInfo == 0);

        Require(aclrtMemcpy(hostA.data(), bytes, a.data, bytes, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS);
        return hostA;
    }
    ```

    The resource objects in the example synchronize the stream before releasing Device memory; when synchronization fails, the corresponding allocations are retained. For complete environment initialization and test exception handling, see the preceding source code.

    The performance self-test collects only the Sgetri target invocation, and the preceding Sgetrf factorization in the example is completed outside that collection interval.
