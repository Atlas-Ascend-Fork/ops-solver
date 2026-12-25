# GetProperty

## 产品支持情况

| **产品**                          | **是否支持** |
| :------------------------------ | :------: |
| Atlas 200I/500 A2 推理产品          |     ×    |
| Atlas 推理系列产品                    |     ×    |
| Atlas 训练系列产品                    |     ×    |
| Atlas A3 训练系列产品/Atlas A3 推理系列产品 |     ×    |
| Atlas A2 训练系列产品/Atlas A2 推理系列产品 |     ×    |
| Ascend 950PR/Ascend 950DT       |     √    |

## 功能说明

- 接口功能

    `aclsolverGetProperty` 查询 ops-solver 库的版本号。每次调用根据 `type` 指定的属性，将主版本号、次版本号或补丁号写入 `value`。

- 示例

    假设库版本为 `9.1.2`，分别调用三次接口，查询结果如下。

    | type | 含义 | `*value` |
    | --- | --- | --- |
    | `ACLSOLVER_MAJOR_VERSION` | 主版本号 | 9 |
    | `ACLSOLVER_MINOR_VERSION` | 次版本号 | 1 |
    | `ACLSOLVER_PATCH_LEVEL` | 补丁号 | 2 |

## 函数原型

- 函数定义

    公开头文件为 [cann_ops_solver.h](../../include/cann_ops_solver.h)。

    ```c
    aclsolverStatus_t aclsolverGetProperty(aclsolverLibraryPropertyType_t type, int* value);
    ```

- 参数说明

    <table>
    <tr>
        <td align="center">参数名</td>
        <td align="center">输入输出</td>
        <td align="center">描述</td>
    </tr>
    <tr>
        <td align="center">type</td>
        <td align="center">输入</td>
        <td align="left">待查询的版本属性，类型为 aclsolverLibraryPropertyType_t，取值见上表。</td>
    </tr>
    <tr>
        <td align="center">value</td>
        <td align="center">输出</td>
        <td align="left">Host 侧的 int 指针，用于接收所查询的版本号分量。</td>
    </tr>
    </table>

- 接口约束

    `value` 必须指向可写的 Host 内存，不得传入 Device 地址。接口不检查指针所在的内存位置。

- 调用实现

    查询在 Host 侧同步完成，无需创建 handle 或 stream，可在 `aclInit` 前调用。返回的版本号与安装包 `version.info` 中 `Version` 字段的前三段数字一致。

- 返回值

    返回类型为 `aclsolverStatus_t`，属性和状态码定义见 [cann_ops_solver_common.h](../../include/cann_ops_solver_common.h)。

    | 返回值 | 含义 |
    | --- | --- |
    | `ACLSOLVER_STATUS_SUCCESS` | 查询成功，结果已写入 `*value`。 |
    | `ACLSOLVER_STATUS_INVALID_VALUE` | `value` 为空指针或 `type` 不受支持。查询失败时不修改输出。 |

## 调用示例

- 完整测试用例见 [get_property_test.cpp](../../tests/get_property/get_property_test.cpp)。

- 核心调用步骤

    分别查询主版本号、次版本号和补丁号。三次调用均成功后，按 `主版本号.次版本号.补丁号` 的格式输出库版本。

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

- 启用 `BUILD_TEST=ON` 后，可在仓库根目录执行以下命令验证接口。

    ```bash
    cmake --build build --target solver_property_test
    (cd build && ctest -R '^solver_property$' --output-on-failure)
    ```
