# GetVersion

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

You can call `aclsolverGetVersion` before `aclInit` and `aclsolverCreate`.
The query requires no solver handle or stream binding.

## Function Description

- Function

    Queries the version of the loaded ops-solver library in a single call and writes the encoded integer to `*version`.

- Version encoding

    For version `major.minor.patch`, the result is `*version = major × 1000 + minor × 100 + patch`.
    Only the first three numeric components of the `Version` field in `version.info` are used. Suffixes are ignored.

- Example

    Library version `9.0.0` yields `9000`. Version `12.3.45` yields `12345`.

## Function Prototype

- Function definition

    The API is declared in [cann_ops_solver.h](../../include/cann_ops_solver.h).

    ```c
    aclsolverStatus_t aclsolverGetVersion(int *version);
    ```

- Parameters

    | Name | Direction | Description |
    | --- | --- | --- |
    | `version` | Output | Pointer to writable Host memory that receives the encoded integer. |

- Constraints

    - `version` must point to writable Host memory for at least one `int`. Do not pass a null pointer or a Device address. The API does not check the memory location.
    - If the minor version exceeds 9 or the patch number exceeds 99, different versions can share the same encoding. In this case the integer alone cannot identify the three components.

- Implementation

    The Host reads the build-time version synchronously. On success, `*version` is available immediately without stream synchronization.

## Return Values

The API returns [aclsolverStatus_t](../../include/cann_ops_solver_common.h) and leaves the output unchanged on failure.

| Return value | Condition |
| --- | --- |
| `ACLSOLVER_STATUS_SUCCESS` | The query succeeded. |
| `ACLSOLVER_STATUS_INVALID_VALUE` | `version` is null. |
| `ACLSOLVER_STATUS_INTERNAL_ERROR` | The encoded version exceeds `INT_MAX`. |

## Invocation Example

- See [solver_version_test.cpp](../../tests/common/solver_version_test.cpp) for the complete test.
- Key steps

    ```cpp
    #include <cstdio>
    #include "cann_ops_solver.h"

    int main()
    {
        int version = 0;
        if (aclsolverGetVersion(&version) != ACLSOLVER_STATUS_SUCCESS)
        {
            return 1;
        }
        std::printf("ops-solver version = %d\n", version);
        return 0;
    }
    ```
