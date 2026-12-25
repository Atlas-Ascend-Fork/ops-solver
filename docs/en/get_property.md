# GetProperty

## Product Support

| **Product**                                             | **Supported** |
| :------------------------------------------------------ | :-----------: |
| Atlas 200I/500 A2 inference products                     |       ×       |
| Atlas inference products                                |       ×       |
| Atlas training products                                 |       ×       |
| Atlas A3 training products/Atlas A3 inference products   |       ×       |
| Atlas A2 training products/Atlas A2 inference products   |       ×       |
| Ascend 950PR/Ascend 950DT                               |       √       |

## Function Description

- Function

    `aclsolverGetProperty` queries the ops-solver library version. Each call writes the major version, minor version, or patch level selected by `type` to `value`.

- Example

    For library version `9.1.2`, three separate calls return the following values.

    | type | Meaning | `*value` |
    | --- | --- | --- |
    | `ACLSOLVER_MAJOR_VERSION` | Major version | 9 |
    | `ACLSOLVER_MINOR_VERSION` | Minor version | 1 |
    | `ACLSOLVER_PATCH_LEVEL` | Patch level | 2 |

## Function Prototype

- Function definition

    The public header is [cann_ops_solver.h](../../include/cann_ops_solver.h).

    ```c
    aclsolverStatus_t aclsolverGetProperty(aclsolverLibraryPropertyType_t type, int* value);
    ```

- Parameters

    <table>
    <tr>
        <td align="center">Parameter</td>
        <td align="center">Input/Output</td>
        <td align="center">Description</td>
    </tr>
    <tr>
        <td align="center">type</td>
        <td align="center">Input</td>
        <td align="left">Version property of type aclsolverLibraryPropertyType_t. See the table above for supported values.</td>
    </tr>
    <tr>
        <td align="center">value</td>
        <td align="center">Output</td>
        <td align="left">Host pointer to an int that receives the requested version component.</td>
    </tr>
    </table>

- Constraints

    `value` must point to writable Host memory. Do not pass a Device address. The API does not check the memory location.

- Implementation

    The query runs synchronously on the Host and requires no handle or stream. It can be called before `aclInit`. The version components match the first three numbers in the `Version` field of the installed package's `version.info` file.

- Return value

    The return type is `aclsolverStatus_t`. See [cann_ops_solver_common.h](../../include/cann_ops_solver_common.h) for the property and status definitions.

    | Return value | Meaning |
    | --- | --- |
    | `ACLSOLVER_STATUS_SUCCESS` | The query succeeded and wrote the result to `*value`. |
    | `ACLSOLVER_STATUS_INVALID_VALUE` | `value` is null or `type` is unsupported. The output remains unchanged on failure. |

## Invocation Example

- See [get_property_test.cpp](../../tests/get_property/get_property_test.cpp) for the complete test.

- Key steps

    Query the major version, minor version, and patch level separately. Print the version in `major.minor.patch` format after all three calls succeed.

    ```c
    #include <stdio.h>

    #include "cann_ops_solver.h"

    int main(void)
    {
        int major = -1;
        int minor = -1;
        int patch = -1;

        if (aclsolverGetProperty(ACLSOLVER_MAJOR_VERSION, &major) != ACLSOLVER_STATUS_SUCCESS ||
            aclsolverGetProperty(ACLSOLVER_MINOR_VERSION, &minor) != ACLSOLVER_STATUS_SUCCESS ||
            aclsolverGetProperty(ACLSOLVER_PATCH_LEVEL, &patch) != ACLSOLVER_STATUS_SUCCESS)
        {
            fprintf(stderr, "Failed to query ops-solver library version.\n");
            return 1;
        }

        printf("ops-solver %d.%d.%d\n", major, minor, patch);
        return 0;
    }
    ```

- With `BUILD_TEST=ON`, run the following commands from the repository root to test the API.

    ```bash
    cmake --build build --target solver_property_test
    (cd build && ctest -R '^solver_property$' --output-on-failure)
    ```
