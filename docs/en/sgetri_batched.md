# SgetriBatched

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

## Function Description

- API function\
    aclsolverSgetriBatched: computes the inverse matrices of a batch of single-precision real matrices, deriving each inverse from the factorized LU and corresponding pivots of each matrix.

- Computation formula
    $$
    C_b A_{\mathrm{original},b} = I
    $$
    where $A_{\mathrm{original},b}$ is the $b$-th original real matrix of order $n \times n$, $C_b$ is the output inverse matrix, and $I$ is the identity matrix of order $n$.

- Example \
    The two raw matrices are:
    ```text
    [2, 0       [5,  0
     0, 4]       0, 10]
    ```
    The input "n" is: 2, and the input "batchSize" is: 2. The packed LU of these two diagonal matrices is the same as the original matrices, and their pivots are [1,2] respectively; in an actual invocation, pass the LU factors and pivots produced by the corresponding factorization.
    The output inverse matrices are:
    ```text
    [0.5, 0         [0.2, 0
     0,   0.25]      0,   0.1]
    ```

## Function Prototype

- Function definition

    The public header file is `cann_ops_solver.h`.

    ```cpp
    aclsolverStatus_t aclsolverSgetriBatched(
        aclsolverHandle_t handle, int n, const float *const Aarray[], int lda,
        const int *PivotArray, float *const Carray[], int ldc,
        int *infoArray, int batchSize);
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
        <td align="left">The numbers of rows and columns of each square matrix, 0≤n≤4096</td>
    </tr>
    <tr>
        <td align="center">Aarray</td>
        <td align="center">Input</td>
        <td align="left">A Device pointer array on the Device; when n&gt;0 and batchSize&gt;0, its length is batchSize, and each item points to a column-major FLOAT32 packed LU, with each matrix allocated at least lda*n elements; it can be nullptr when n=0</td>
    </tr>
    <tr>
        <td align="center">lda</td>
        <td align="center">Input</td>
        <td align="left">The stride between the start elements of two adjacent columns of each input matrix, lda≥max(1,n); when n&gt;32, lda-n≤16383 is also required</td>
    </tr>
    <tr>
        <td align="center">PivotArray</td>
        <td align="center">Input</td>
        <td align="left">A contiguous Device INT32 array with a length of batchSize*n; group b is PivotArray[b*n+k], holding the 1-based pivots of the corresponding LU; nullptr indicates no pivoting</td>
    </tr>
    <tr>
        <td align="center">Carray</td>
        <td align="center">Output</td>
        <td align="left">A Device pointer array on the Device; when n&gt;0 and batchSize&gt;0, its length is batchSize, and each item points to an independent column-major FLOAT32 inverse matrix, with each matrix allocated at least ldc*n elements; it can be nullptr when n=0</td>
    </tr>
    <tr>
        <td align="center">ldc</td>
        <td align="center">Input</td>
        <td align="left">The stride between the start elements of two adjacent columns of each output matrix, ldc≥max(1,n); when n&gt;32, ldc-n≤16383 is also required</td>
    </tr>
    <tr>
        <td align="center">infoArray</td>
        <td align="center">Output</td>
        <td align="left">A Device INT32 array with a length of batchSize; each matrix independently reports 0, a positive singularity index, or a negative parameter index, and the numbering does not count handle. It cannot be nullptr when batchSize>0 (if null, ACLSOLVER_STATUS_INVALID_VALUE is returned, rejected by the Device(info) check of BatchedArgument, real_lu_common.h:35)</td>
    </tr>
    <tr>
        <td align="center">batchSize</td>
        <td align="center">Input</td>
        <td align="left">The number of matrices, a Host int, batchSize≥0 and ≤10000000; over-limit or negative values return `ACLSOLVER_STATUS_INVALID_VALUE` and write only the first slot of infoArray = -8 (batchSize is the 8th non-handle parameter; over-limit and negative values both write only the first slot — the count is unknown so the array length cannot be determined, and an over-limit value must not trigger extra writes over the legitimate info buffer; if the first slot is not a valid Device slot, nothing is written and the call still returns `ACLSOLVER_STATUS_INVALID_VALUE`); the actual capacity is still limited by the available device memory</td>
    </tr>
    </table>

- Operator constraints:

  - Each input matrix must be a factorized LU, and PivotArray must correspond to the factorization result; nullptr indicates LU without pivoting.
  - Both input and output matrices use Device column-major order, with valid lda and ldc padding supported; the output matrices do not overlap with each other, and do not overlap with the valid access ranges of the input matrices, pivots, INFO, and the two Device pointer arrays. Different buffers can be located in different areas of the same Device allocation; read-only area overlap between input matrices is allowed.
  - Both the pointer array itself and the matrices it points to are on the Device; input matrices can be located in separate allocations.
  - When batchSize=0, the invocation returns successfully after scalar parameter validation; when n=0 and batchSize>0, Aarray, PivotArray, and Carray can be nullptr, and only a valid Device infoArray (at least batchSize INT32 values) is required, writing 0 to all slots; lda and ldc must still be ≥1.
  - The workspace is managed internally by the handle, and the computation API has no caller workspace parameter.
  - Valid matrix elements must be finite FLOAT32 numbers. A, pivots, and INFO must satisfy the alignment and capacity requirements of their respective types.
  - INFO is a Device output; the return code reports the parameter, resource, or execution status. Synchronize the stream associated with the handle before reading INFO and numerical results, and check both the return code and INFO.
  - Some Device metadata and finite value validation synchronize the caller's stream; matrix numerical computation is executed on AI Core.
  - Inputs, outputs, pivots, pointer arrays, and workspace remain valid until computation completes; repeated serial invocations with the same input on the same stream remain bit-wise consistent.

- Invocation implementation

    The Host completes parameter validation and launches the Ascend C kernel function on the stream associated with the handle; the temporary workspace is managed with the handle.

- Return value

    Successful submission returns `ACLSOLVER_STATUS_SUCCESS`; a null handle returns `ACLSOLVER_STATUS_HANDLE_IS_NULLPTR`, invalid parameters return `ACLSOLVER_STATUS_INVALID_VALUE`, and kernel dispatch or execution failure returns `ACLSOLVER_STATUS_EXECUTION_FAILED`. Resource or runtime failures return the corresponding `aclsolverStatus_t`. For the status definitions, see [cann_ops_solver_common.h](../../include/cann_ops_solver_common.h).

## Invocation Example

- Complete code example: [SgetriBatched basic test](../../tests/sgetri_batched/sgetri_batched_test.cpp); for build and test instructions, see [tests/sgetri_batched](../../tests/sgetri_batched/README_en.md).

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
    std::vector<float> SgetriBatchedExample(aclsolverHandle_t handle, aclrtStream stream)
    {
        Require(aclsolverSetStream(handle, stream) == ACLSOLVER_STATUS_SUCCESS);
        const int n = 2, batchSize = 2;
        const float host0[] = {2, 0, 0, 4}, host1[] = {5, 0, 0, 10};
        const size_t bytes = sizeof(host0);
        DeviceBuffer a0(bytes, stream), a1(bytes, stream), c0(bytes, stream), c1(bytes, stream);
        Require(aclrtMemcpy(a0.data, bytes, host0, bytes, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS);
        Require(aclrtMemcpy(a1.data, bytes, host1, bytes, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS);
        const float *hostInputs[] = {a0.As<float>(), a1.As<float>()};
        float *hostOutputs[] = {c0.As<float>(), c1.As<float>()};
        DeviceBuffer inputs(sizeof(hostInputs), stream), outputs(sizeof(hostOutputs), stream);
        DeviceBuffer info(batchSize * sizeof(int), stream);
        Require(aclrtMemcpy(inputs.data, sizeof(hostInputs), hostInputs, sizeof(hostInputs),
                            ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS);
        Require(aclrtMemcpy(outputs.data, sizeof(hostOutputs), hostOutputs, sizeof(hostOutputs),
                            ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS);
        const int hostPivots[] = {1, 2, 1, 2};
        DeviceBuffer piv(sizeof(hostPivots), stream);
        Require(aclrtMemcpy(piv.data, sizeof(hostPivots), hostPivots, sizeof(hostPivots),
                            ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS);
        Require(aclsolverSgetriBatched(handle, n, inputs.As<const float *>(), n,
                                      piv.As<int>(), outputs.As<float *>(), n, info.As<int>(), batchSize) == ACLSOLVER_STATUS_SUCCESS);
        Require(aclrtSynchronizeStream(stream) == ACL_SUCCESS);
        int hostInfo[batchSize] = {-1, -1};
        Require(aclrtMemcpy(hostInfo, sizeof(hostInfo), info.data, sizeof(hostInfo),
                            ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS);
        Require(hostInfo[0] == 0 && hostInfo[1] == 0);
        std::vector<float> result(batchSize * n * n);
        Require(aclrtMemcpy(result.data(), bytes, c0.data, bytes, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS);
        Require(aclrtMemcpy(result.data() + n * n, bytes, c1.data, bytes, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS);
        return result;
    }
    ```

    The resource objects in the example synchronize the stream before releasing Device memory; when synchronization fails, the corresponding allocations are retained. For complete environment initialization and test exception handling, see the preceding source code.
