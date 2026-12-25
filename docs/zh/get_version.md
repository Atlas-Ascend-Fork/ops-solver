# GetVersion

## 产品支持情况

| **产品**                          | **是否支持** |
| :------------------------------ | :------: |
| Atlas 200I/500 A2 推理产品          |     ×    |
| Atlas 推理系列产品                    |     ×    |
| Atlas 训练系列产品                    |     ×    |
| Atlas A3 训练系列产品/Atlas A3 推理系列产品 |     ×    |
| Atlas A2 训练系列产品/Atlas A2 推理系列产品 |     ×    |
| Ascend 950PR/Ascend 950DT       |     √    |

## 上下游接口

`aclsolverGetVersion` 是库级公共接口，可在 `aclInit` 和 `aclsolverCreate` 之前独立调用。
查询版本号无需创建 solver handle，也无需通过 `aclsolverSetStream` 绑定计算流。

## 功能说明

- 接口功能

    一次查询当前加载的 ops-solver 库的完整版本号，将编码后的整数写入 `*version`。

- 版本号编码

    设库版本为 `major.minor.patch`，则 `*version = major × 1000 + minor × 100 + patch`。
    只使用安装包 `version.info` 中 `Version` 字段的前三段数字，忽略版本后缀。

- 示例

    库版本为 `9.0.0` 时，输出为 `9000`。库版本为 `12.3.45` 时，输出为 `12345`。

## 函数原型

- 函数定义

    接口声明见 [cann_ops_solver.h](../../include/cann_ops_solver.h)。

    ```c
    aclsolverStatus_t aclsolverGetVersion(int *version);
    ```

- 参数说明

    | 参数名 | 输入输出 | 描述 |
    | --- | --- | --- |
    | `version` | 输出 | 指向 Host 侧可写内存的指针，用于接收整数版本号。 |

- 算子约束

    - `version` 不可为空，须指向至少能容纳一个 `int` 的可写 Host 内存。接口不检查内存位置，不得传入 Device 地址。
    - 次版本号大于 9 或补丁号大于 99 时，编码可能重叠，不能仅凭返回的整数还原各版本分量。

- 调用实现

    接口在 Host 侧同步读取构建时写入库中的版本信息。查询成功后可直接读取 `*version`，无需同步计算流。

## 返回值

接口返回 [aclsolverStatus_t](../../include/cann_ops_solver_common.h)。调用失败时不修改输出值。

| 返回值 | 触发条件 |
| --- | --- |
| `ACLSOLVER_STATUS_SUCCESS` | 查询成功。 |
| `ACLSOLVER_STATUS_INVALID_VALUE` | `version` 为空指针。 |
| `ACLSOLVER_STATUS_INTERNAL_ERROR` | 编码结果超过 `INT_MAX`。 |

## 调用示例

- 完整测试用例见 [solver_version_test.cpp](../../tests/common/solver_version_test.cpp)。
- 核心调用步骤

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
