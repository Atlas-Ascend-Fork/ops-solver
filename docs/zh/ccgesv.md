# CCgesv

## 产品支持情况

| 产品 | 是否支持 |
| :--- | :---: |
| <term>Atlas 200I/500 A2 推理产品</term> | × |
| <term>Atlas 推理系列产品</term> | × |
| <term>Atlas 训练系列产品</term> | × |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term> | × |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> | × |
| <term>Ascend 950PR/Ascend 950DT</term> | √ |

已实测设备为 Ascend 950PR。表中 Atlas 训练系列产品指非 A2 代际的历史产品。
使用仓库 README 中配套的 CANN Toolkit。其他架构保留公开接口，非空 handle
返回 `ACLSOLVER_STATUS_ARCH_MISMATCH`，空 handle 返回 `ACLSOLVER_STATUS_HANDLE_IS_NULLPTR`，不访问输入或输出。

## 上下游接口

LU 分解在工作区的 A 副本上完成，分解和上三角回代都由本接口自己的设备端程序完成，不依赖其他算子的实现。
已有 LU 因子时用回代求解见 [Cgetrs](cgetrs.md)（Cgetrs 只支持 Atlas A2/A3，本接口为 950 专属，两者不能在同一平台上配合使用），超定最小二乘见 [CCgels](ccgels.md)。

## 功能说明

求解方阵线性方程组 `A * X = B`，A 为 `n × n`，B 与 X 为 `n × nrhs`，全程使用 COMPLEX64。

- 对 A 的工作区副本做列主元 LU 分解，得到 `P * A = L * U`，主元行号写入 dipiv。
- 先求 `X = U \ (L \ (P * B))`，再做同精度迭代求精：计算残差 `R = B - A * X`（乘积与累加带误差补偿），
  求解 `L * U * D = P * R` 并更新 `X = X + D`，直到
  `‖R‖∞ < √n · ‖X‖∞ · ‖A‖∞ · ε` 或 `R` 精确为零，其中 ε 为单精度机器精度 2^-23（`FLT_EPSILON`）。
- 收敛时 dA 保持不变。做了 49 次修正后残差仍未满足收敛条件，或残差出现非有限值时，dA 被 L、U 覆盖
  （此时与只做一次主精度分解求解的结果等价），niter 为负值，接口返回 `ACLSOLVER_STATUS_IRS_OUT_OF_RANGE`。
- U 的某个对角元精确为零时，dinfo 报告其位置，dX 保持不变，接口返回 `ACLSOLVER_STATUS_IRS_OUT_OF_RANGE`，`niter` 为 -3。

- 示例 \
    输入"dA"为与 [Cgetrs 示例](cgetrs.md)同一矩阵的 4 阶复数（实部形式）系数矩阵 $A_0$：

    ```text
    [(4.0, 0.0), (3.0, 0.0), (2.0, 0.0), (1.0, 0.0)
     (3.0, 0.0), (4.0, 0.0), (3.0, 0.0), (2.0, 0.0)
     (2.0, 0.0), (3.0, 0.0), (4.0, 0.0), (3.0, 0.0)
     (1.0, 0.0), (2.0, 0.0), (3.0, 0.0), (4.0, 0.0)]
    ```

    输入"n"为：4\
    输入"nrhs"为：1\
    输入"dB"为：

    ```text
    [(10.0, 0.0)
     (8.0, 0.0)
     (8.0, 0.0)
     (10.0, 0.0)]
    ```

    调用"aclsolverDnCCgesv"算子后，\
    输出"dX"为 $A_0 X=B$ 的解（数值满足上式的收敛条件，numpy 可复核）：

    ```text
    [(3.0, 0.0)
     (-1.0, 0.0)
     (-1.0, 0.0)
     (3.0, 0.0)]
    ```

    输出"dipiv"为分解的 1-based 主元行号；输出"niter"为收敛时已做的残差评估次数，不小于 1；输出"dinfo"为 0。

## 函数原型

```c
aclsolverStatus_t aclsolverDnCCgesv_bufferSize(
    aclsolverHandle_t handle, int n, int nrhs,
    aclsolverFloatComplex *dA, int ldda, int *dipiv,
    aclsolverFloatComplex *dB, int lddb, aclsolverFloatComplex *dX, int lddx,
    void *dwork, size_t *lwork_bytes);

aclsolverStatus_t aclsolverDnCCgesv(
    aclsolverHandle_t handle, int n, int nrhs,
    aclsolverFloatComplex *dA, int ldda, int *dipiv,
    aclsolverFloatComplex *dB, int lddb, aclsolverFloatComplex *dX, int lddx,
    void *dWorkspace, size_t lwork_bytes, int *niter, int *dinfo);
```

## 参数说明

| 参数 | 归属 | 说明 |
| --- | --- | --- |
| handle | Host | 已创建的 solver handle（执行入口须先经 `aclsolverSetStream` 绑定非空 stream，未绑定返回 `ACLSOLVER_STATUS_INVALID_VALUE`；查询入口不使用 stream） |
| n、nrhs | Host 标量 | `n >= 0`，`nrhs >= 0` |
| dA、ldda | Device 输入 / Host 标量 | 列主序 `ldda × n`，`ldda >= max(1,n)`；`niter` 为 -5 或 -50 时被 L、U 覆盖，其余情况保持不变 |
| dipiv | Device 输出 | n 个 INT32；`dipiv[i]` 为第 i 行互换到的行号（1-based）。`n = 0` 或 `nrhs = 0` 时不写入 |
| dB、lddb | Device 只读输入 / Host 标量 | 列主序 `lddb × nrhs`，`lddb >= max(1,n)`；接口不写入 dB（dA 与 dB 重叠时的例外见“约束与状态”） |
| dX、lddx | Device 输出 / Host 标量 | 列主序 `lddx × nrhs`，`lddx >= max(1,n)`；`dinfo > 0` 时保持不变 |
| dwork | Device 参数 | bufferSize 为接口兼容保留的参数，可传 NULL，不读取或写入 |
| dWorkspace | Device 工作区 | 按查询结果使用 `aclrtMalloc` 分配；不与 dA、dipiv、dB、dX、dinfo 重叠 |
| lwork_bytes | Host | 查询时为 size_t 输出指针；计算时为字节数，不是复数元素个数 |
| niter | Host 输出 | 可写 int 指针。正值：收敛时已做的残差评估次数，不小于 1，为 1 表示初始解已满足收敛条件、没有做修正；`niter` 为负表示求解失败：`-3`：分解失败（本接口中为 `U` 的对角元恰好为零，`dinfo > 0`）；`-5`：计算过程中发生溢出（本接口中为残差非有限）；`-50`：做了 49 次修正后，第 50 次残差评估仍未收敛；空问题时为 0；输入含非有限值而被拒绝时也为 0；执行过程中出错而返回 `ACLSOLVER_STATUS_EXECUTION_FAILED` 等错误码时，为开始执行前写入的 0；参数检查未通过时不写入 niter。不可为 nullptr，也不可指向 Device 内存（否则写 `dinfo = -12` 并返回 `ACLSOLVER_STATUS_INVALID_VALUE`，niter 为第 12 个非 handle 参数） |
| dinfo | Device 输出 | 可写 INT32；0 成功，`-i` 为参数非法（编号不计 handle），正值 i 表示 U(i,i) 精确为零（1-based）。不可为 nullptr（为空返回 `ACLSOLVER_STATUS_INVALID_VALUE`，不写任何输出） |

## 约束与状态

- 类型为 `aclsolverFloatComplex` / COMPLEX64；仅列主序，不支持广播。
- `n` 和 `nrhs` 只要求非负，不设上限，可用的规模由可用内存决定（工作区随 `n²` 和 `n·nrhs` 增长），并处理空问题。
- 大规模问题请用 `ACL_MEM_MALLOC_HUGE_FIRST` 或 `ACL_MEM_MALLOC_HUGE_ONLY` 申请设备内存。设备内存分为大页和普通页两个池，`ACL_MEM_MALLOC_NORMAL_ONLY` 只能使用普通页池，该池的容量远小于设备内存的总容量。接口需要的设备内存约为矩阵大小的两倍（矩阵本身和工作区中的 LU 副本），再加上随 `n·nrhs` 增长的右端项工作区（`y`、残差和修正三个缓冲区，各 `n·nrhs` 个复数）。
- `n` 或 `nrhs` 为负、leading dimension 小于规定值时，执行与 `bufferSize` 查询两个入口共用同一校验并返回
  `ACLSOLVER_STATUS_INVALID_VALUE`（`n` 为负写 `dinfo = -1`，`nrhs` 为负写 `dinfo = -2`，编号不计 handle）。
- 任一维度为 0 时成功返回：不访问矩阵，不写入 dipiv，写入 Host niter=0 和 Device dinfo=0；niter 和 dinfo 仍须有效。
- `bufferSize` 查询时 dA、dipiv、dB、dX 不参与尺寸推导（既不读内容也不读地址），允许传 nullptr；
  执行入口要求上述缓冲区及 dWorkspace 非空并属于当前 Device，容量与对齐满足各自足迹。
- dipiv、dX、dWorkspace 不得与任何其他缓冲区重叠，dinfo 不得与数据缓冲区重叠；重叠时返回 `ACLSOLVER_STATUS_INVALID_VALUE`
  并把被写缓冲区的参数序号的负值写入 dinfo（dinfo 自身重叠时不写）。dA 与 dB 可以重叠，但此时 `niter` 为 -5 或 -50 的话，dB 中与 dA 重叠的部分会随 dA 一起被 L、U 覆盖。
- `lwork_bytes` 小于查询结果写 `dinfo = -11`，dWorkspace 为空写 `dinfo = -10`。
- A、B 必须为有限复数，否则返回 `ACLSOLVER_STATUS_INVALID_VALUE`，并分别写 `dinfo = -3`、`dinfo = -6`。
- ldda、lddb 的填充区域、dB 的内容及 dX 的填充区域保持不变；dA 与 dB 重叠时的例外见本节上面关于缓冲区重叠的说明。
- 主计算在 AI Core 完成，不调用 CPU 求解。

## 输入检查与同步开销

非空计算路径在下发主计算前，先由设备端扫描 A 与 B 的全部有效元素检查 NaN/Inf，
随后同步 handle 对应的 stream，并把 4 字节检查结果复制到 Host，以同步返回
`ACLSOLVER_STATUS_INVALID_VALUE`。该同步也会等待同一 stream 上此前排队的任务。
之后每次求精迭代结束都要同步一次 stream 并回读 8 字节状态，用来判断是否收敛并写回 niter，
因此本接口不是完全异步的；返回时计算已经完成，可以直接读取 dX、dipiv 和 dinfo。
空问题与参数拒绝路径不执行输入扫描。

## 返回值

`aclsolverDnCCgesv` 与 `aclsolverDnCCgesv_bufferSize` 均返回 `aclsolverStatus_t`：

| 返回 | 含义 |
| --- | --- |
| `ACLSOLVER_STATUS_SUCCESS` | 调用成功且方程组已求解（含空问题），此时 `niter` 不为负 |
| `ACLSOLVER_STATUS_IRS_OUT_OF_RANGE` | 求解失败，即 `niter` 为 -3、-5 或 -50；失败的原因由 `niter` 和 `dinfo` 报告 |
| `ACLSOLVER_STATUS_INVALID_VALUE` | handle 之外的参数、缓冲区、工作区或范围非法，或输入含非有限值；执行入口写对应的 `dinfo` 负值 |
| `ACLSOLVER_STATUS_HANDLE_IS_NULLPTR` | handle 为空 |
| `ACLSOLVER_STATUS_ARCH_MISMATCH` | 非 Ascend 950 平台 |
| `ACLSOLVER_STATUS_EXECUTION_FAILED` | 输入检查或迭代状态的 stream 同步失败，或 kernel 入队失败 |
| `ACLSOLVER_STATUS_MAPPING_ERROR` | 输入检查结果或迭代状态回拷至 Host 失败 |
| `ACLSOLVER_STATUS_INTERNAL_ERROR` | 查询 AIV 核数失败，或查询参数的指针属性、Device 内存分配范围失败 |
| handle/stream 相关错误 | 由底层 handle 或 stream 状态返回 |

## 调用与测试

查询 `lwork_bytes`，分配相应字节的 Device 工作区；niter 在 Host 分配，dipiv、dinfo、dX 在 Device 分配。
调用返回后直接读取结果。示例入口与精度、填充、奇异矩阵、未收敛时写回 L/U、空问题和参数守卫用例见
[ccgesv_test.cpp](../../tests/ccgesv/ccgesv_test.cpp)；声明式冒烟套件见 [cases.json](../../tests/ccgesv/st/cases.json)。
