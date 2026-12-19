# SmatinvBatched

## Product Support

|Product             |  Supported  |
|:-------------------------|:----------:|
|  <term>Atlas 200I/500 A2 inference products</term>    |     ×    |
|  <term>Atlas inference products</term>    |     ×    |
|  <term>Atlas training products</term>    |     ×    |
|  <term>Atlas A3 training products/Atlas A3 inference products</term>   | To be verified |
|  <term>Atlas A5 training products/Atlas A5 inference products</term>   | To be verified |
|  <term>Atlas A2 training products/Atlas A2 inference products</term>     | To be verified |
|  <term>Ascend 950PR</term>   |     √    |
|  <term>Ascend 950DT</term>   |  To be verified  |


Note: "Atlas training products" in the table refers to historical training products of the pre-A2 generation; the support status of Atlas A2 training/inference products (including 910B) is marked separately.

This real Device API completed self-verification on Ascend 950PR and the matching CANN 9.0.0 environment listed in the repository README; the other products marked "To be verified" still require regression on the corresponding platforms.

<term>Ascend 950DT</term> of the same architecture reuses the same arch35 code (with the same mechanism as real operators such as sgels/sgeqrf); "To be verified" in the table only means the lack of measured regression records on that platform, not that the code is not adapted.

## Function Description

- API function\
    aclsolverSmatinvBatched: computes the inverse matrices of a batch of single-precision real matrices. The input is raw small matrices, and LU factorization and inversion are completed inside the API, with n≤32.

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
    The input "n" is: 2, and the input "batchSize" is: 2. The input matrices remain unchanged, and the inverse matrices are written into the Device matrices pointed to by the separate Ainv.
    The output inverse matrices are:
    ```text
    [0.5, 0         [0.2, 0
     0,   0.25]      0,   0.1]
    ```

## Function Prototype

- Function definition

    The public header file is `cann_ops_solver.h`.

    ```cpp
    aclsolverStatus_t aclsolverSmatinvBatched(
        aclsolverHandle_t handle, int n, const float *const A[], int lda,
        float *const Ainv[], int lda_inv, int *info, int batchSize);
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
        <td align="left">The numbers of rows and columns of each square matrix, 0≤n≤32</td>
    </tr>
    <tr>
        <td align="center">A</td>
        <td align="center">Input</td>
        <td align="left">A Device pointer array on the Device, with a length of batchSize; each item points to a raw FLOAT32 square matrix in column-major order, allocated with at least lda*n elements</td>
    </tr>
    <tr>
        <td align="center">lda</td>
        <td align="center">Input</td>
        <td align="left">The stride between the start elements of two adjacent columns of each input matrix, lda≥max(1,n)</td>
    </tr>
    <tr>
        <td align="center">Ainv</td>
        <td align="center">Output</td>
        <td align="left">A Device pointer array on the Device, with a length of batchSize; each item points to an independent column-major FLOAT32 inverse matrix, allocated with at least lda_inv*n elements</td>
    </tr>
    <tr>
        <td align="center">lda_inv</td>
        <td align="center">Input</td>
        <td align="left">The stride between the start elements of two adjacent columns of each output matrix, lda_inv≥max(1,n)</td>
    </tr>
    <tr>
        <td align="center">info</td>
        <td align="center">Output</td>
        <td align="left">A Device INT32 array with a length of batchSize; each matrix independently reports 0, a positive singularity index, or a negative parameter index, and the numbering does not count handle. It cannot be nullptr when batchSize>0 (if null, ACLSOLVER_STATUS_INVALID_VALUE is returned, rejected by the Device(info) check of BatchedArgument, real_lu_common.h:35)</td>
    </tr>
    <tr>
        <td align="center">batchSize</td>
        <td align="center">Input</td>
        <td align="left">The number of matrices, a Host int, batchSize≥0 and ≤10000000; over-limit or negative values return `ACLSOLVER_STATUS_INVALID_VALUE` and write only the first slot of info = -7 (batchSize is the 7th non-handle parameter; over-limit and negative values both write only the first slot — the count is unknown so the array length cannot be determined, and an over-limit value must not trigger extra writes over the legitimate info buffer; if the first slot is not a valid Device slot, nothing is written and the call still returns `ACLSOLVER_STATUS_INVALID_VALUE`); the actual capacity is still limited by the available device memory</td>
    </tr>
    </table>

- Operator constraints:

  - This API takes raw matrices as the input, internally completes LU factorization with pivoting and inversion, and has no public pivot parameter.
  - Both input and output matrices use Device column-major order, with valid lda and lda_inv padding supported. Except for overlap between read-only input matrices, the validation ranges of the matrices, INFO, and the two Device pointer arrays must not overlap with each other; these non-overlapping ranges can be located at different positions of the same Device allocation.
  - Both the pointer array itself and the matrices it points to are on the Device; input matrices can be located in separate allocations.
  - n greater than 32 returns ACLSOLVER_STATUS_INVALID_VALUE; batchSize=0 returns successfully, and when n=0 and batchSize>0, 0 is written to all INFO slots.
  - The workspace is managed internally by the handle, and the computation API has no caller workspace parameter.
  - Valid matrix elements must be finite FLOAT32 numbers. A, pivots, and INFO must satisfy the alignment and capacity requirements of their respective types.
  - INFO is a Device output; the return code reports the parameter, resource, or execution status. Synchronize the stream associated with the handle before reading INFO and numerical results, and check both the return code and INFO.
  - Some Device metadata and finite value validation synchronize the caller's stream; matrix numerical computation is executed on AI Core.
  - Inputs, outputs, pivots, pointer arrays, and workspace remain valid until computation completes; repeated serial invocations with the same input on the same stream remain bit-wise consistent.

- Invocation implementation

    The Host completes parameter validation and launches the Ascend C kernel function on the stream associated with the handle; the temporary workspace is managed with the handle.

- Return value

    Successful submission returns `ACLSOLVER_STATUS_SUCCESS`; a null handle returns `ACLSOLVER_STATUS_HANDLE_IS_NULLPTR`, and invalid parameters return `ACLSOLVER_STATUS_INVALID_VALUE`. Resource or runtime failures return the corresponding `aclsolverStatus_t`. For the status definitions, see [cann_ops_solver_common.h](../../include/cann_ops_solver_common.h).

## Invocation Example

- Complete code example: [SmatinvBatched basic test](../../tests/smatinv_batched/smatinv_batched_test.cpp); for build and test instructions, see [tests/smatinv_batched](../../tests/smatinv_batched/README_en.md).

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
    std::vector<float> SmatinvBatchedExample(aclsolverHandle_t handle, aclrtStream stream)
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
        Require(aclsolverSmatinvBatched(handle, n, inputs.As<const float *>(), n,
                                       outputs.As<float *>(), n, info.As<int>(), batchSize) == ACLSOLVER_STATUS_SUCCESS);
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
