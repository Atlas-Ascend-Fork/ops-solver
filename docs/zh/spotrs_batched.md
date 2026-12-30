# SpotrsBatched

## 产品支持情况

| 产品 | 是否支持 |
|:---|:---:|
| Atlas 200I/500 A2 推理产品、Atlas 推理系列产品、Atlas 训练系列产品 | × |
| Atlas A2 训练系列产品/Atlas A2 推理系列产品 | × |
| Atlas A3 训练系列产品/Atlas A3 推理系列产品 | × |
| Ascend 950PR | √ |
| Ascend 950DT | √ |

## 功能说明

`aclsolverSpotrsBatched` 使用批量 Cholesky 因子求解单 RHS 线性方程组：

$$
A_{0,b}x_b=b_b,\qquad A_{0,b}=L_b L_b^T\ \text{或}\ U_b^T U_b.
$$

`Aarray` 中的矩阵为 [SpotrfBatched](spotrf_batched.md) 等接口成功分解后的因子，保持只读；
`Barray` 中的右端项原地覆盖为解。矩阵和向量均可分别分配。

## 函数原型

```cpp
aclsolverStatus_t aclsolverSpotrsBatched(
    aclsolverHandle_t handle, aclsolverFillMode_t uplo,
    int n, int nrhs, float *Aarray[], int lda,
    float *Barray[], int ldb, int *info, int batchSize);
```

## 参数说明

| 参数 | 输入/输出 | 内存位置及说明 |
|:---|:---:|:---|
| `handle` | 输入 | 由 `aclsolverCreate` 创建并关联计算流的句柄 |
| `uplo` | 输入 | 各因子所在三角，须与分解时一致 |
| `n` | 输入 | 矩阵阶数，`0 <= n <= 4096` |
| `nrhs` | 输入 | 有效计算仅支持 `nrhs=1` |
| `Aarray` | 输入 | Device 指针数组，每个 Device FLOAT32 因子按列主序存放至少 `lda*n` 个元素 |
| `lda` | 输入 | 因子列跨度（float 元素数），`max(1,n) <= lda <= 16384`，超限返回 `ACLSOLVER_STATUS_INVALID_VALUE` |
| `Barray` | 输入/输出 | Device 指针数组，每个槽位指向至少 `ldb` 个 float 的 Device 缓冲区；前 n 个元素从 RHS 覆盖为解 |
| `ldb` | 输入 | RHS 列跨度（float 元素数），`max(1,n) <= ldb <= 16384`，超限返回 `ACLSOLVER_STATUS_INVALID_VALUE` |
| `info` | 输出 | `int*`，不可为 nullptr（为空返回 `ACLSOLVER_STATUS_INVALID_VALUE`，info 为第 8 个非 handle 参数）。`batchSize>0` 时为至少容纳 `batchSize` 个槽位的 Device 缓冲区；具体写入范围见「返回值」。 |
| `batchSize` | 输入 | 非负 `int`，可执行规模受实际内存资源约束 |

## 返回值

接口返回值见[公共约定](cholesky.md#接口公共约定)。
Host 参数校验失败时 `batchSize>0` 向全部槽位写入同一个首个非法参数的
错误编号（负值，按 `uplo,n,nrhs,Aarray,lda,Barray,ldb,info,batchSize` 从 1 开始编号；
`batchSize=0` 时不写，`batchSize<0` 仅写首个槽位）。设备侧指针槽位检查在计算前并行遍历
全部槽位，由单一线程把全局结果写入首槽：任一 A 槽位为空写 `info[0]=-4`，否则任一 B 槽位
为空写 `info[0]=-6`，通过时 `info[0]=0`；首槽之外的槽位不被该检查写入、保持调用前值，
矩阵索引不通过 info 返回，调用者须整体修正指针数组后重新调用。此时不修改 RHS。
合法空问题不启动求解。当 `batchSize=0` 时成功返回且不写 info；当 `n=0` 且 `batchSize>0` 时只把 `info[0]` 写为 0，其余槽位保持调用前的值。
本接口不重新判断因子正定性或检测零对角，应先逐个确认分解的 infoArray 均为 0。

## 算子约束

当 `n > 0` 且 `batchSize > 0` 时，Host 入口在提交计算前将 Device 指针数组复制到 Host，并等待句柄绑定流完成复制，再检查矩阵存储区间是否重叠。该等待也可能包含同一流上先前排队的任务。计算本身仍是异步提交。

- 仅支持 FLOAT32，有效计算（`n>0 && batchSize>0`）仅支持单 RHS：此时 `nrhs != 1`（含 `nrhs=0`）返回 `ACLSOLVER_STATUS_INVALID_VALUE` 并写全部 info 槽位 = -3（`nrhs` 为第 3 参数，编号不计 handle）；`n` 超出 `[0, 4096]` 同返回 `ACLSOLVER_STATUS_INVALID_VALUE` 并写全部 info 槽位 = -2；`batchSize < 0` 仅写首个 info 槽位 = -9。
- 空问题（`n=0` 或 `batchSize=0`）允许非负 nrhs、空 Aarray/Barray；
  仍须满足 `max(1,n) <= lda/ldb <= 16384` 并传入非空 info。空问题的 info 写入规则见「返回值」。
- 有效计算要求每个指针槽位有效，各输出向量相互独立且不与因子、指针数组和 info 重叠。
  因子全部存储保持不变，RHS 的 padding 保持不变。
  Aarray 保持任务指定及 cuSOLVER 的 `float *Aarray[]` 原型；其只读输入语义由契约和测试保证。
- 无 workspace 参数，也不申请内部 GM scratch；指针数组、因子、RHS、info 均须保持有效直到流完成。

## 调用示例

完整代码见 [`cholesky_test.cpp`](../../tests/cholesky/cholesky_test.cpp)。
下面沿用样例的 `Check(int)`；`dAarray`、`dBarray` 均为 Device 指针数组，
`dInfo` 为容纳 `batchSize` 个 Device `int` 的状态数组（下例假设 `n > 0` 且 `batchSize > 0`）。调用前应已检查各因子的分解结果。

```cpp
Check(aclsolverSpotrsBatched(handle, uplo, n, 1, dAarray, lda, dBarray, ldb, dInfo, batchSize));
Check(aclrtSynchronizeStream(stream));
int solveInfo = 0;
Check(aclrtMemcpy(&solveInfo, sizeof(solveInfo), dInfo, sizeof(solveInfo),
                  ACL_MEMCPY_DEVICE_TO_HOST));
// 求解成功且所有因子有效时，solveInfo == 0，各 Barray 槽位保存对应解向量。
```

## 编译运行

在已完成[环境和依赖准备](../../tests/cholesky/README.md#编译运行)的 solver 仓根目录执行：

```bash
bash build.sh --soc=ascend950 --ops=cholesky --run
```

共享 `cholesky_test` 覆盖两个三角方向、真实 Device 指针数组和因子不变性。
