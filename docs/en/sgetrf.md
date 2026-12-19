# Sgetrf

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

- [Sgetri inversion](sgetri.md): the Device column-major packed LU can be directly reused (same Device memory contract);
- [Sgetrs solving](sgetrs.md): the in-repo samples run on Atlas A2/A3, and the samples of this API are verified on Ascend 950. When reusing factors across environments, first retrieve the LU factors and pivots, and then rearrange them into Host row-major order per the [layout description of Sgetrs](sgetrs.md#upstream-and-downstream-apis).

## Function Description

- API function\
    aclsolverSgetrf: performs LU factorization on a real matrix.

- Computation formula
    $$
    P \cdot A = L \cdot U
    $$
    where $P$ denotes performing the row swaps in the order of the returned pivots; $A$ is a real matrix of order $m \times n$, and $P$ is a permutation matrix. Let $k=\min(m,n)$; then $L$ is an $m\times k$ unit lower trapezoidal matrix, and $U$ is a $k\times n$ upper trapezoidal matrix. In the square case, they are unit lower triangular and upper triangular matrices respectively.

- Example \
    The input "A" is:
    ```
    [4.0, 3.0, 2.0, 1.0
     3.0, 4.0, 3.0, 2.0
     2.0, 3.0, 4.0, 3.0
     1.0, 2.0, 3.0, 4.0]
    ```
    The input "m" is: 4\
    The input "n" is: 4\
    After invoking the "aclsolverSgetrf" operator, \
    the output "A" stores L and U merged:
    ```
    [4, 3, 2, 1
     0.75, 1.75, 1.5, 1.25
     0.5, 0.8571429, 1.7142857, 1.4285714
     0.25, 0.7142857, 0.8333333, 1.6666667]
    ```
    The output "ipiv" is the pivot information:
    ```
    [1, 2, 3, 4]
    ```

## Function Prototype

- Function definition

    The public header file is `cann_ops_solver.h`.

    ```cpp
    aclsolverStatus_t aclsolverSgetrf_bufferSize(
        aclsolverHandle_t handle, int m, int n, float *A, int lda, int *Lwork);

    aclsolverStatus_t aclsolverSgetrf(
        aclsolverHandle_t handle, int m, int n, float *A, int lda,
        float *Workspace, int *devIpiv, int *devInfo);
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
        <td align="center">m</td>
        <td align="center">Input</td>
        <td align="left">Number of rows of matrix A, m≥0; m≤8192 is directly supported, and for m>8192 only shapes with n≥64 (entering the blocked LU path), a workspace element count representable as an int, and within the per-core UB capacity bound of the blocked chain (the m-linear resident buffers of the pack/panel/unpack kernels must fit the per-core UB budget; oversized shapes are rejected synchronously by both bufferSize and exec, issue #1493) are accepted, while all other shapes return ACLSOLVER_STATUS_INVALID_VALUE from both entries (issue #685); the numerical acceptance of this task covers m≤4096</td>
    </tr>
    <tr>
        <td align="center">n</td>
        <td align="center">Input</td>
        <td align="left">Number of columns of matrix A, n≥0; the number of workspace elements must be representable as an int, and the total allocation must fit the device memory capacity; the numerical acceptance of this task covers n≤4096</td>
    </tr>
    <tr>
        <td align="center">A</td>
        <td align="center">Input/Output</td>
        <td align="left">Device FLOAT32, with the logical shape [m,n]; column-major A[c*lda+r], allocated with at least lda*n elements. The input is the raw matrix, and the output is the packed LU, with the unit diagonal of L not stored</td>
    </tr>
    <tr>
        <td align="center">lda</td>
        <td align="center">Input</td>
        <td align="left">The stride between the start elements of two adjacent columns, counted in FLOAT32 elements, lda≥max(1,m)</td>
    </tr>
    <tr>
        <td align="center">Workspace</td>
        <td align="center">Input/Temporary</td>
        <td align="left">Device FLOAT32 workspace, which must not overlap with A, pivots, or INFO; the capacity is at least the Lwork elements returned by bufferSize</td>
    </tr>
    <tr>
        <td align="center">devIpiv</td>
        <td align="center">Output</td>
        <td align="left">Device INT32, 1-based row swap indices; nullptr indicates no pivoting, with a length of min(m,n)</td>
    </tr>
    <tr>
        <td align="center">devInfo</td>
        <td align="center">Output</td>
        <td align="left">Device INT32, with a length of 1; 0 for success, and a positive value k indicates the first U(k,k)=0. Parameter errors are filled with -i when it is safe to write back, and the numbering does not count handle. It cannot be nullptr (if null, ACLSOLVER_STATUS_INVALID_VALUE is returned: the parameter validation of FactorArgument returns parameter number 7 because devInfo is not a Device pointer, sgetrf_host.cpp:86; CheckSingle is executed only when devInfo is non-null)</td>
    </tr>
    <tr>
        <td align="center">Lwork</td>
        <td align="center">Query output</td>
        <td align="left">The Host int output of bufferSize, in the unit of FLOAT32 elements, with the actual number of bytes being Lwork*sizeof(float)</td>
    </tr>
    </table>

- Operator constraints:

  - m and n can be 0. Empty problems return successfully and write devInfo=0, and devInfo must still be a valid Device INT32. When m==0 or n==0, A, Workspace, and devIpiv are not read, and A, Workspace, and the optional devIpiv can be nullptr.
  - When devIpiv is nullptr, no pivot swapping is performed; when non-null, min(m,n) 1-based row swap indices are returned.
  - First invoke aclsolverSgetrf_bufferSize, and allocate the Device workspace according to the returned number of FLOAT32 elements; A can be nullptr during the query, and Lwork must point to a Host int.
  - m, n, lda, and the allocation capacity must satisfy the constraints in the preceding table; the workspace query rejects element counts exceeding the int representable range.
  - Valid matrix elements must be finite FLOAT32 numbers. The A, Workspace, pivots, and INFO of non-empty problems must satisfy the alignment and capacity requirements of their respective types.
  - The execution entry checks the non-empty ranges used by A, Workspace, devIpiv, and devInfo for pairwise overlap: any conflict returns ACLSOLVER_STATUS_INVALID_VALUE; a conflict involving devInfo does not write to devInfo, and other conflicts write -i into devInfo when it is safe to write back, where i is the argument number of the conflicting buffer.
  - INFO is a Device output; the return code reports the parameter, resource, or execution status. Synchronize the stream associated with the handle before reading INFO and numerical results, and check both the return code and INFO.
  - Some Device metadata and finite value validation synchronize the caller's stream; matrix numerical computation is executed on AI Core.
  - Inputs, outputs, pivots, pointer arrays, and workspace remain valid until computation completes; repeated serial invocations with the same input on the same stream remain bit-wise consistent.

- Invocation implementation

    The Host completes parameter validation and launches the Ascend C kernel function on the stream associated with the handle; the query API only returns the required workspace capacity.

- Return value

    Successful submission returns `ACLSOLVER_STATUS_SUCCESS`; a null handle returns `ACLSOLVER_STATUS_HANDLE_IS_NULLPTR`, invalid parameters return `ACLSOLVER_STATUS_INVALID_VALUE`, and kernel launch or device execution failure returns `ACLSOLVER_STATUS_EXECUTION_FAILED`. Resource or runtime failures return the corresponding `aclsolverStatus_t`. For the status definitions, see [cann_ops_solver_common.h](../../include/cann_ops_solver_common.h).

## Invocation Example

- Complete code example: [Sgetrf basic test](../../tests/sgetrf/sgetrf_test.cpp); for build and test instructions, see [tests/sgetrf](../../tests/sgetrf/README_en.md).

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
    std::vector<float> SgetrfExample(aclsolverHandle_t handle, aclrtStream stream)
    {
        Require(aclsolverSetStream(handle, stream) == ACLSOLVER_STATUS_SUCCESS);
        const int n = 4, lda = n;
        // Column-major input for the matrix in the example above.
        std::vector<float> hostA = {4, 3, 2, 1, 3, 4, 3, 2,
                                    2, 3, 4, 3, 1, 2, 3, 4};
        const size_t bytes = hostA.size() * sizeof(float);
        DeviceBuffer a(bytes, stream), piv(n * sizeof(int), stream), info(sizeof(int), stream);
        Require(aclrtMemcpy(a.data, bytes, hostA.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS);
        int factorWork = 0;
        Require(aclsolverSgetrf_bufferSize(handle, n, n, a.As<float>(), lda, &factorWork)
                == ACLSOLVER_STATUS_SUCCESS);
        DeviceBuffer workspace(static_cast<size_t>(factorWork) * sizeof(float), stream);
        Require(aclsolverSgetrf(handle, n, n, a.As<float>(), lda, workspace.As<float>(),
                               piv.As<int>(), info.As<int>()) == ACLSOLVER_STATUS_SUCCESS);
        Require(aclrtSynchronizeStream(stream) == ACL_SUCCESS);
        int hostInfo = -1;
        Require(aclrtMemcpy(&hostInfo, sizeof(hostInfo), info.data, sizeof(hostInfo),
                            ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS);
        Require(hostInfo == 0);

        Require(aclrtMemcpy(hostA.data(), bytes, a.data, bytes, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS);
        return hostA;
    }
    ```

    The resource objects in the example synchronize the stream before releasing Device memory; when synchronization fails, the corresponding allocations are retained. For complete environment initialization and test exception handling, see the preceding source code.
