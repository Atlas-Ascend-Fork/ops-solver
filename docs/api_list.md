# 算子列表

> 说明：
>
> - **算子目录**：算子名均为小写下划线形式；交付件按类型分置——源码在 `src/<算子目录>/`、测试在 `tests/<算子目录>/`、说明文档在 `docs/zh/<算子目录>.md`，根目录 `examples/` 为预留示例目录（当前为空）。目录介绍参见[项目目录](./zh/install/dir_structure.md)。
> - **算子执行硬件单元**以表格和各算子说明为准。旧接口 `aclsolverCheevj` 包含 AI Core 与 Host CPU 数值计算分支。关于AI Core详细介绍参见[《Ascend C算子开发》](https://hiascend.com/document/redirect/CannCommunityOpdevAscendC)中"概念原理和术语 > 硬件架构与数据处理原理"。
> - **算子接口列表**：为方便调用算子，CANN提供一套C API执行算子，以aclsolver为前缀，接口风格参考cuSolver。

项目提供的所有算子分类和算子列表如下：

<table><thead>
  <tr>
    <th rowspan="2">算子分类</th>
    <th rowspan="2">算子目录</th>
    <th colspan="2">算子实现</th>
    <th rowspan="2">算子执行硬件单元</th>
    <th rowspan="2">说明</th>
  </tr>
  <tr>
    <th>op_kernel</th>
    <th>op_host</th>
  </tr></thead>
<tbody>
  <tr>
    <td>solver</td>
    <td><a href="./zh/cgetrf.md">cgetrf</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>单精度复数矩阵LU分解，P * A = L * U；使用Ascend950 Device列主序、显式工作空间与Device主元/状态。</td>
  </tr>
  <tr>
    <td>solver</td>
    <td><a href="./zh/cgetri.md">cgetri</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>单精度复数矩阵求逆，输入LU及主元，原地输出逆矩阵；使用Ascend950 Device列主序和显式工作空间。</td>
  </tr>
  <tr>
    <td>solver</td>
    <td><a href="./zh/sgetrf.md">sgetrf</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>单精度实数矩阵LU分解，P * A = L * U；支持950PR Device列主序、workspace查询和Device主元/INFO。</td>
  </tr>
  <tr>
    <td>solver</td>
    <td><a href="./zh/xhetrf.md">xhetrf</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core / Host CPU（按精度分发）</td>
    <td>对厄米特不定矩阵进行 Bunch-Kaufman 分解，支持禁用主元选取。</td>
  </tr>
  <tr>
    <td>solver</td>
    <td><a href="./zh/xsytrf.md">xsytrf</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core / Host CPU（按精度分发）</td>
    <td>对实对称或复对称不定矩阵进行 Bunch-Kaufman 分解，支持禁用主元选取。</td>
  </tr>
  <tr>
    <td>solver</td>
    <td><a href="./zh/xsytrs.md">xsytrs</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core / Host CPU（按精度分发）</td>
    <td>使用已有的分解结果求解实对称或复对称不定线性方程组，支持多列右端项。</td>
  </tr>
  <tr>
    <td>solver</td>
    <td><a href="./zh/spotrf.md">spotrf</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>单精度矩阵cholesky分解，计算单精度矩阵A的LL^T分解，A = L * L^T，L为下三角矩阵，L^T为上三角矩阵。</td>
  </tr>
  <tr>
    <td>solver</td>
    <td><a href="./zh/sgeqrf.md">sgeqrf</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>单精度矩阵QR分解，计算单精度矩阵A的QR分解，A = Q * R，其中Q为正交矩阵，R为上梯形矩阵（方阵时为上三角矩阵）。</td>
  </tr>
  <tr>
    <td>solver</td>
    <td><a href="./zh/cgeqrf.md">cgeqrf</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>复数矩阵QR分解，计算复数矩阵A的QR分解，A = Q * R，其中Q为酉矩阵，R为上梯形矩阵（方阵时为上三角矩阵）。</td>
  </tr>
  <tr>
    <td>solver</td>
    <td><a href="./zh/cungqr.md">cungqr</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>复数矩阵显式正交因子生成，由 Cgeqrf 产生的前 k 个 Householder 反射器构造完整酉矩阵的前 n 列，得到 m × n 的 Q 并原地覆盖 A；要求 m >= n >= k >= 0，k=0 时输出单位矩阵前 n 列。</td>
  </tr>
  <tr>
    <td>solver</td>
    <td><a href="./zh/cungtr.md">cungtr</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>用 Chetrd 返回的反射子原地生成单精度酉矩阵 Q。</td>
  </tr>
  <tr>
    <td>solver</td>
    <td><a href="./zh/cunmqr.md">cunmqr</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>复数矩阵酉变换乘法，使用 Cgeqrf 返回的 Householder 反射器对矩阵 C 施加 Q 或 Q^H 变换（左乘/右乘、是否转置共四种组合），原地覆盖 C。</td>
  </tr>
  <tr>
    <td>solver</td>
    <td><a href="./zh/ccgels.md">ccgels</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>复数最小二乘求解，以 COMPLEX64 主精度分解并求解 min ||A X - B||_F（m >= n），X 写入独立输出缓冲区，B 保持不变。</td>
  </tr>
  <tr>
    <td>solver</td>
    <td><a href="./zh/ccgesv.md">ccgesv</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>单精度复数方阵线性方程组求解，LU 分解加同精度迭代求精；dA 在收敛时保持不变，输出主元序列与迭代次数。</td>
  </tr>
  <tr>
    <td>solver</td>
    <td><a href="./zh/sgetri.md">sgetri</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>单精度实数矩阵求逆，输入已分解LU及主元，原地输出逆矩阵；支持950PR Device接口和workspace查询。</td>
  </tr>
  <tr>
    <td>solver</td>
    <td><a href="./zh/xtrtri.md">xtrtri</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core / Host CPU（按精度分发）</td>
    <td>原地求上三角或下三角矩阵的逆，支持单位对角和非单位对角。</td>
  </tr>
  <tr>
    <td>solver</td>
    <td><a href="./zh/xhetrs.md">xhetrs</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core / Host CPU（按精度分发）</td>
    <td>使用已有的分解结果求解复 Hermitian 不定线性方程组，支持多列右端项。</td>
  </tr>
  <tr>
    <td>solver</td>
    <td><a href="./zh/cmatinv_batched.md">cmatinv_batched</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>原始复数小矩阵直接批量求逆，n≤32、0≤batchSize≤10000000；Device指针数组与逐矩阵状态。</td>
  </tr>
  <tr>
    <td>solver</td>
    <td><a href="./zh/cgetri_batched.md">cgetri_batched</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>从LU及主元批量求逆，支持小矩阵和大矩阵；Device指针数组、独立输出与逐矩阵状态。</td>
  </tr>
  <tr>
    <td>solver</td>
    <td><a href="./zh/syevj.md">syevj</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Ascend 950 单精度实对称矩阵 Jacobi 特征值分解，可选计算特征向量。</td>
  </tr>
  <tr>
    <td>solver</td>
    <td><a href="./zh/syevj_batched.md">syevj_batched</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Ascend 950 批量求解单精度实对称矩阵的特征值和可选的特征向量，支持按矩阵排序。</td>
  </tr>
  <tr>
    <td>solver</td>
    <td><a href="./zh/cheevj.md">cheevj</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core（A5），AI Core / Host CPU（旧接口）</td>
    <td>单精度复数 Hermitian 矩阵特征值分解，可选计算特征向量。Ascend 950 使用 <a href="./zh/dn_cheevj.md">aclsolverDnCheevj</a>。</td>
  </tr>
  <tr>
    <td>solver</td>
    <td><a href="./zh/cheevj_batched.md">cheevj_batched</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>Ascend 950 批量求解单精度复数 Hermitian 矩阵的特征值和可选的特征向量，逐矩阵返回收敛状态。</td>
  </tr>
  <tr>
    <td>solver</td>
    <td><a href="./zh/sgetrs.md">sgetrs</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>单精度线性方程组求解，利用LU分解结果求解单精度线性方程组 AX = B。</td>
  </tr>
  <tr>
    <td>solver</td>
    <td><a href="./zh/cgetrs.md">cgetrs</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>复数线性方程组求解，利用LU分解结果求解复数线性方程组 AX = B。</td>
  </tr>
  <tr>
    <td>solver</td>
    <td><a href="./zh/cpotrf.md">cpotrf</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>复数矩阵Cholesky分解，计算复数矩阵A的Cholesky分解，根据需求解 A = L * L^H 或 A = U^H * U，L为下三角矩阵，U为上三角矩阵。</td>
  </tr>
  <tr>
    <td>solver</td>
    <td><a href="./zh/cpotrs.md">cpotrs</a></td>
    <td>✓</td><td>✓</td><td>AI Core</td>
    <td>利用复数 Cholesky 因子求解线性方程组。</td>
  </tr>
  <tr>
    <td>solver</td>
    <td><a href="./zh/cpotri.md">cpotri</a></td>
    <td>✓</td><td>✓</td><td>AI Core</td>
    <td>利用复数 Cholesky 因子求原矩阵的逆，并原地写回逆矩阵的所选三角部分。</td>
  </tr>
  <tr>
    <td>solver</td>
    <td><a href="./zh/cpotrf_batched.md">cpotrf_batched</a></td>
    <td>✓</td><td>✓</td><td>AI Core</td>
    <td>设备指针数组的批量复数 Cholesky 分解。</td>
  </tr>
  <tr>
    <td>solver</td>
    <td><a href="./zh/cpotrs_batched.md">cpotrs_batched</a></td>
    <td>✓</td><td>✓</td><td>AI Core</td>
    <td>设备指针数组的批量复数 Cholesky 求解（nrhs=1）。</td>
  </tr>
  <tr>
    <td>solver</td>
    <td><a href="./zh/sgetri_batched.md">sgetri_batched</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>单精度实数批量求逆，输入LU和主元；950PR Device列主序，独立输出，逐矩阵INFO。</td>
  </tr>
  <tr>
    <td>solver</td>
    <td><a href="./zh/smatinv_batched.md">smatinv_batched</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>单精度实数小矩阵直接批量求逆，n≤32；950PR Device列主序，独立输出，逐矩阵INFO。</td>
  </tr>
  <tr>
    <td>solver</td>
    <td><a href="./zh/cholesky.md#单精度实数-cholesky">cholesky（950）</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>单精度实数正定矩阵的 <a href="./zh/spotrf.md#ascend-950-接口">Spotrf 分解</a>、<a href="./zh/spotrs.md">Spotrs 求解</a>、<a href="./zh/spotri.md">Spotri 求逆</a>，以及 <a href="./zh/spotrf_batched.md">SpotrfBatched 批量分解</a>和 <a href="./zh/spotrs_batched.md">SpotrsBatched 批量单 RHS 求解</a>。源码和测试共用 cholesky 目录。</td>
  </tr>
  <tr>
    <td>solver</td>
    <td><a href="./zh/sorgqr.md">sorgqr</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>由 Sgeqrf 输出的 Householder 表示生成正交因子 Q 的前 n 列，Q = H(1) H(2) ... H(k)。</td>
  </tr>
  <tr>
    <td>solver</td>
    <td><a href="./zh/sorgtr.md">sorgtr</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>用 Ssytrd 返回的反射子原地生成单精度正交矩阵 Q。</td>
  </tr>
  <tr>
    <td>solver</td>
    <td><a href="./zh/sormqr.md">sormqr</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>用 QR 分解的正交因子 Q 乘矩阵 C，支持从左/右施加以及是否转置共六种组合，Q 以 Householder 表示给出、不需显式展开。</td>
  </tr>
  <tr>
    <td>solver</td>
    <td><a href="./zh/xlarft.md">xlarft</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>由 k 个基本反射子构造块反射子的三角因子 T，I - V T V^T 即对应的块反射子，支持 FORWARD/BACKWARD 两种次序。</td>
  </tr>
  <tr>
    <td>solver</td>
    <td><a href="./zh/sgels.md">sgels</a></td>
    <td>✓</td>
    <td>✓</td>
    <td>AI Core</td>
    <td>单精度实数超定最小二乘求解，min ||A X - B||（m >= n），内部走 QR 分解：A = Q R 后解 X = R^-1 (Q^T B)(1:n, :)。</td>
  </tr>
</tbody></table>

复数 QR 与最小二乘接口（Ascend 950PR，AI Core）：

| 算子目录 | API 文档 | 功能 |
| --- | --- | --- |
| `src/cgeqrf/arch35` | [Cgeqrf](zh/cgeqrf.md) | COMPLEX64 QR 分解 |
| `src/cungqr/arch35` | [Cungqr](zh/cungqr.md) | Householder 反射器生成显式 Q |
| `src/cunmqr/arch35` | [Cunmqr](zh/cunmqr.md) | 左右酉变换 |
| `src/ccgels/arch35` | [CCgels](zh/ccgels.md) | 方阵及超定复数最小二乘 |
| `src/ccgesv/arch35` | [CCgesv](zh/ccgesv.md) | 复数方阵 LU 求解与迭代求精 |

## 算子接口

ops-solver提供类似cuSolver风格的C API接口，通过handle管理上下文：

### 库版本查询接口

| 接口 | 说明 |
| --- | --- |
| [aclsolverGetProperty](zh/get_property.md) | 每次查询一个版本属性（`ACLSOLVER_MAJOR_VERSION`、`ACLSOLVER_MINOR_VERSION` 或 `ACLSOLVER_PATCH_LEVEL`），无需创建 handle 或初始化 CANN 上下文。 |
| [aclsolverGetVersion](zh/get_version.md) | 一次查询 ops-solver 的整数版本号，无需创建 handle。 |

### Handle管理接口
| 接口 | 说明 |
|------|------|
| `aclsolverCreate` | 创建 solver handle（输出参数须为有效指针，且调用前 `*handle` 必须为 `nullptr`）。 |
| `aclsolverDestroy` | 销毁solver handle |
| `aclsolverSetStream` | 设置计算流 |
| `aclsolverGetStream` | 获取计算流 |

### 确定性模式接口

| 接口 | 说明 |
|------|------|
| [`aclsolverDnSetDeterministicMode`](zh/deterministic_mode.md) | 设置 handle 的确定性模式，默认要求按位确定的结果。 |
| [`aclsolverDnGetDeterministicMode`](zh/deterministic_mode.md) | 查询 handle 当前的确定性模式。 |

### 参数与日志接口

| 接口 | 说明 |
|------|------|
| [aclsolverDnCreateParams](zh/create_params.md) | 创建通用（X前缀）接口的参数对象，各例程取默认算法；输出参数会直接被覆盖，调用前无需初始化。 |
| [aclsolverDnDestroyParams](zh/destroy_params.md) | 销毁参数对象；传入未经`aclsolverDnCreateParams`创建或已销毁的指针时返回`ACLSOLVER_STATUS_INVALID_VALUE`，不会访问该指针。 |
| [aclsolverDnSetAdvOptions](zh/set_adv_options.md) | 为参数对象中的指定例程选择算法；可接受的例程与算法组合见接口说明，其他组合返回`ACLSOLVER_STATUS_INVALID_VALUE`。 |
| [aclsolverDnLoggerSetCallback](zh/logger_set_callback.md) | 设置日志回调；传入`nullptr`表示取消回调，此后日志写入文件或标准输出。 |
| [aclsolverDnLoggerSetFile](zh/logger_set_file.md) | 设置日志输出文件；文件由调用方管理，在日志输出被重新设置或者进程结束之前必须保持打开。 |
| [aclsolverDnLoggerOpenFile](zh/logger_open_file.md) | 按路径打开日志输出文件；文件由库管理，在日志输出被重新设置或调用`aclsolverDnLoggerForceDisable`时关闭；拒绝空字符串、符号链接和非普通文件。 |
| [aclsolverDnLoggerSetLevel](zh/logger_set_level.md) | 设置日志的最大级别，取值范围为0到5，默认为0（关闭）。 |
| [aclsolverDnLoggerSetMask](zh/logger_set_mask.md) | 设置日志掩码，默认为0（关闭）。 |
| [aclsolverDnLoggerForceDisable](zh/logger_force_disable.md) | 关闭本次运行中的日志，之后的日志设置不能重新开启日志；清空日志回调并关闭库打开的日志文件。 |

日志默认关闭，也可以在进程启动前通过环境变量开启：`ACLSOLVERDN_LOG_LEVEL`（级别，0到5）、`ACLSOLVERDN_LOG_MASK`（掩码）和`ACLSOLVERDN_LOG_FILE`（输出文件路径，其中第一个`%i`会被替换为进程号）。级别和掩码都有效时才会有日志输出，取值无效时日志保持关闭；指定的文件无法打开时，日志输出到标准输出。通过环境变量指定的文件在创建时仅赋予当前用户读写权限；文件已存在、属于当前用户且是普通文件时，日志追加写入，符号链接和非普通文件会被拒绝。日志接口的设置优先于环境变量；特权进程不读取这些环境变量。

### Jacobi 特征值求解参数

以下 C 接口使用 Host 上的 `aclsolverSyevjInfo_t`，返回 `aclsolverStatus_t`。同一参数对象的操作须串行执行。

| 接口 | 说明 |
|------|------|
| `aclsolverDnCreateSyevjInfo(&info)` | 创建独立的参数对象。调用前将 `info` 初始化为 `NULL`，分配失败返回 `ACLSOLVER_STATUS_ALLOC_FAILED`。 |
| `aclsolverDnDestroySyevjInfo(info)` | 释放该对象。销毁后若要复用变量，先将其置为 `NULL`。 |
| `aclsolverDnXsyevjSetTolerance(info, tolerance)` | 设置双精度相对容差。默认值 0 表示按计算精度选用机器精度。 |
| `aclsolverDnXsyevjSetMaxSweeps(info, maxSweeps)` | 设置 Jacobi 扫描次数上限，必须为正数，默认为 100。 |
| `aclsolverDnXsyevjSetSortEig(info, sortEig)` | 仅影响 `SsyevjBatched` 和 `CheevjBatched`，0 关闭排序，非零启用升序排序（默认）。单矩阵始终升序。 |
| `aclsolverDnXsyevjGetResidual(handle, info, &residual)` | 用 `double` 返回最后一次单矩阵求解结束时非对角部分的 Frobenius 范数。 |
| `aclsolverDnXsyevjGetSweeps(handle, info, &executedSweeps)` | 用 `int` 返回最后一次单矩阵求解实际完成的扫描次数。 |

查询使用 `aclsolverHandle_t` 和 Host 输出指针。尚无计算结果时返回 `ACLSOLVER_STATUS_INTERNAL_ERROR`，批量求解后返回 `ACLSOLVER_STATUS_NOT_SUPPORTED`，查询失败时保留输出原值。
`aclsolverDnCheevj`、`aclsolverDnSsyevj` 及其批量接口共用这组参数接口。旧接口 `aclsolverCheevj` 不接收该参数对象，调用它不会更新查询结果。

### Jacobi SVD 辅助接口（Ascend950）

| 接口 | 说明 |
|------|------|
| `aclsolverDnCreateGesvdjInfo` | 创建 Host 配置对象。传入有效的输出指针，调用前将 `*info` 初始化为 `nullptr`。 |
| `aclsolverDnDestroyGesvdjInfo` | 销毁配置对象。传入 `nullptr` 时返回成功。 |
| `aclsolverDnXgesvdjSetTolerance` | 设置 Jacobi SVD 相对收敛容差。默认使用求解数据类型的机器精度。 |
| `aclsolverDnXgesvdjSetMaxSweeps` | 设置最大扫描轮数，默认值为 100。 |
| `aclsolverDnXgesvdjSetSortEig` | 设置批量求解的奇异值排序方式。默认按降序排列，关闭排序后不保证顺序。 |
| `aclsolverDnXgesvdjGetResidual` | 查询最近一次单矩阵求解的内部残差范数，即残差矩阵各元素模平方之和的平方根。 |
| `aclsolverDnXgesvdjGetSweeps` | 查询最近一次单矩阵求解实际执行的扫描轮数。 |

两个查询接口均需有效的 solver handle 和 Host 输出指针。首次求解前，查询成功并写入零。最近一次求解为批量求解时，查询返回 `ACLSOLVER_STATUS_NOT_SUPPORTED`，输出保持不变。

### 算子计算接口

| 接口 | 说明 |
|------|------|
| [aclsolverCgetrf_bufferSize](zh/cgetrf.md) | LU工作空间查询，Host输出复数元素数 |
| [aclsolverCgetrf](zh/cgetrf.md) | 复数矩阵LU分解，Device列主序 |
| [aclsolverCgetri_bufferSize](zh/cgetri.md) | 求逆工作空间查询，Host输出复数元素数 |
| [aclsolverCgetri](zh/cgetri.md) | 从LU及主元原地求逆，Device列主序 |
| [aclsolverSgetrf_bufferSize](zh/sgetrf.md) | 单矩阵LU分解workspace查询，返回FLOAT32元素数 |
| [aclsolverSgetrf](zh/sgetrf.md) | 单精度实数矩阵LU分解，Device列主序 |
| [aclsolverDnXhetrf_bufferSize](zh/xhetrf_buffer_size.md) | 查询厄米特不定矩阵分解所需的 Device 和 Host 工作区字节数。 |
| [aclsolverDnXhetrf](zh/xhetrf.md) | 对厄米特不定矩阵进行 Bunch-Kaufman 分解，支持禁用主元选取。 |
| [aclsolverDnXsytrf_bufferSize](zh/xsytrf_buffer_size.md) | 查询对称不定矩阵分解所需的 Device 和 Host 工作区字节数。 |
| [aclsolverDnXsytrf](zh/xsytrf.md) | 对实对称或复对称不定矩阵进行 Bunch-Kaufman 分解，支持禁用主元选取。 |
| [aclsolverDnXsytrs_bufferSize](zh/xsytrs_buffer_size.md) | 查询求解实对称或复对称不定线性方程组所需的 Device 和 Host 工作区字节数。 |
| [aclsolverDnXsytrs](zh/xsytrs.md) | 使用已有的分解结果求解实对称或复对称不定线性方程组，支持多列右端项。 |
| [`aclsolverSpotrf`](zh/spotrf.md) | 单精度 Cholesky 分解；A2/A3 与 Ascend 950 使用不同原型，详见接口说明 |
| [aclsolverSgeqrf](zh/sgeqrf.md) | 单精度矩阵QR分解 |
| [aclsolverSgeqrf_bufferSize](zh/sgeqrf.md) | 单精度矩阵 QR 分解 workspace 查询（FLOAT32 元素数） |
| [aclsolverSorgqr](zh/sorgqr.md) / [aclsolverSorgqr_bufferSize](zh/sorgqr.md) | 显式生成正交矩阵 Q 及工作空间查询 |
| [aclsolverDnSorgtr_bufferSize](zh/sorgtr_buffer_size.md) | 查询 aclsolverDnSorgtr 所需的 Device 工作区大小，单位为 FLOAT32 元素个数。 |
| [aclsolverDnSorgtr](zh/sorgtr.md) | 用 Ssytrd 返回的反射子原地生成单精度正交矩阵 Q。 |
| [aclsolverSormqr](zh/sormqr.md) / [aclsolverSormqr_bufferSize](zh/sormqr.md) | 正交变换乘法及工作空间查询 |
| [aclsolverXlarft](zh/xlarft.md) / [aclsolverXlarft_bufferSize](zh/xlarft.md) | 块反射子三角因子 T 生成及工作空间查询（字节） |
| [aclsolverSSgels](zh/sgels.md) / [aclsolverSSgels_bufferSize](zh/sgels.md) | 单精度线性最小二乘求解及工作空间查询（字节） |
| [aclsolverCgeqrf](zh/cgeqrf.md) | A2/A3 复数矩阵QR分解（七参数 C++ 接口） |
| [aclsolverSgetri_bufferSize](zh/sgetri.md) | 单矩阵求逆workspace查询，返回FLOAT32元素数 |
| [aclsolverSgetri](zh/sgetri.md) | 单精度实数矩阵求逆，输入LU和主元 |
| [aclsolverDnXtrtri_bufferSize](zh/xtrtri_buffer_size.md) | 查询三角矩阵求逆所需的 Device 和 Host 工作区字节数。 |
| [aclsolverDnXtrtri](zh/xtrtri.md) | 原地求上三角或下三角矩阵的逆，支持单位对角和非单位对角。 |
| [aclsolverDnXhetrs_bufferSize](zh/xhetrs_buffer_size.md) | 查询求解复 Hermitian 不定线性方程组所需的 Device 和 Host 工作区字节数。 |
| [aclsolverDnXhetrs](zh/xhetrs.md) | 使用已有的分解结果求解复 Hermitian 不定线性方程组，支持多列右端项。 |
| [aclsolverSgetriBatched](zh/sgetri_batched.md) | 单精度实数批量求逆，输入LU和主元 |
| [aclsolverSmatinvBatched](zh/smatinv_batched.md) | 单精度实数小矩阵直接批量求逆，n≤32 |
| [aclsolverCmatinvBatched](zh/cmatinv_batched.md) | 原始复数小矩阵直接批量求逆，n≤32、`0≤batchSize≤10000000`，Device指针数组 |
| [aclsolverCgetriBatched](zh/cgetri_batched.md) | 从LU及主元批量求逆，Device指针数组 |
| [aclsolverDnSsyevj_bufferSize](zh/syevj.md) | 查询 Device 工作区大小，单位为 float 元素 |
| [aclsolverDnSsyevj](zh/syevj.md) | FP32 实对称矩阵 Jacobi 特征值分解，可选输出特征向量 |
| [aclsolverDnCheevj_bufferSize](zh/dn_cheevj.md) | 查询 Device 工作区大小，单位为 aclsolverFloatComplex 元素 |
| [aclsolverDnCheevj](zh/dn_cheevj.md) | Ascend 950 单精度复数 Hermitian 矩阵 Jacobi 特征值分解，可选输出特征向量 |
| [aclsolverDnSsyevjBatched_bufferSize](zh/syevj_batched.md) | 查询整批矩阵需要的 Device 工作区大小，单位为 float 元素 |
| [aclsolverDnSsyevjBatched](zh/syevj_batched.md) | 对连续打包的 FP32 实对称矩阵做 Jacobi 特征分解，逐矩阵返回收敛状态 |
| [aclsolverDnCheevjBatched_bufferSize](zh/cheevj_batched.md) | 查询整批矩阵所需的 Device 工作区大小，单位为 aclsolverFloatComplex 元素 |
| [aclsolverDnCheevjBatched](zh/cheevj_batched.md) | 对连续打包的 FP32 复数 Hermitian 矩阵做 Jacobi 特征分解，逐矩阵返回收敛状态 |
| [aclsolverCheevj](zh/cheevj.md) | 单精度复数Hermitian矩阵特征值分解 |
| [aclsolverDnSgesvdj_bufferSize](zh/gesvdj.md) | 实数Jacobi SVD工作区查询，返回FLOAT32元素数（Ascend 950） |
| [aclsolverDnSgesvdj](zh/gesvdj.md) | 实数矩阵Jacobi SVD，支持jobz/econ，返回V（Ascend 950） |
| [aclsolverDnCgesvdj_bufferSize](zh/gesvdj.md) | 复数Jacobi SVD工作区查询，返回COMPLEX64元素数（Ascend 950） |
| [aclsolverDnCgesvdj](zh/gesvdj.md) | 复数矩阵Jacobi SVD，实数奇异值降序，返回V（Ascend 950） |
| [aclsolverDnSgesvdjBatched_bufferSize](zh/gesvdj_batched.md) | 实数连续批Jacobi SVD总工作区查询，m、n均不超过32（Ascend 950） |
| [aclsolverDnSgesvdjBatched](zh/gesvdj_batched.md) | 实数连续批Jacobi SVD，全尺寸U/V，逐批info（Ascend 950） |
| [aclsolverDnCgesvdjBatched_bufferSize](zh/gesvdj_batched.md) | 复数连续批Jacobi SVD总工作区查询，m、n均不超过32（Ascend 950） |
| [aclsolverDnCgesvdjBatched](zh/gesvdj_batched.md) | 复数连续批Jacobi SVD，支持sortEig，逐批info（Ascend 950） |
| [aclsolverCgeqrf](zh/cgeqrf.md) / [aclsolverCgeqrf_bufferSize](zh/cgeqrf.md) | 950 复数 QR 分解及工作区查询（C 接口） |
| [aclsolverCungqr](zh/cungqr.md) / [aclsolverCungqr_bufferSize](zh/cungqr.md) | 显式 Q 构造及工作区查询 |
| [aclsolverDnCungtr_bufferSize](zh/cungtr_buffer_size.md) | 查询 aclsolverDnCungtr 所需的 Device 工作区大小，单位为 COMPLEX64 元素个数。 |
| [aclsolverDnCungtr](zh/cungtr.md) | 用 Chetrd 返回的反射子原地生成单精度酉矩阵 Q。 |
| [aclsolverCunmqr](zh/cunmqr.md) / [aclsolverCunmqr_bufferSize](zh/cunmqr.md) | 酉变换及工作区查询 |
| [aclsolverCCgels](zh/ccgels.md) / [aclsolverCCgels_bufferSize](zh/ccgels.md) | 复数最小二乘及工作区查询 |
| [aclsolverDnCCgesv](zh/ccgesv.md) / [aclsolverDnCCgesv_bufferSize](zh/ccgesv.md) | 复数方阵线性方程组求解（LU 分解加迭代求精）及工作区查询 |
| [aclsolverSgetrs](zh/sgetrs.md) | 单精度线性方程组求解 |
| [aclsolverCgetrs](zh/cgetrs.md) | 复数线性方程组求解（C ABI，复数形参为 aclFloatComplex） |
| `aclsolverCpotrf` | 复数矩阵Cholesky分解；A2/A3（返回 `aclError` 的 Host 缓冲契约）与 Ascend 950（返回 `aclsolverStatus_t` 的 Device 缓冲契约）使用不同原型，详见[接口说明](zh/cpotrf.md) |

### 复数 LU/求逆接口迁移

上述四个复数计算接口及两个查询接口使用 `aclsolverStatus_t`、`aclFloatComplex` 和 Device 列主序约定。
这是破坏性变更（Breaking change）：旧 Host 调用方需修改内存管理、调用顺序和返回值判断，并重新编译链接。
单矩阵 `Workspace`、主元和 `devInfo` 位于 Device；查询输出 `Lwork` 位于 Host，单位为复数元素数。
批量接口使用 Device 指针数组，逐矩阵输出 `info`，不再以 `n=32` 划分两种接口；`CgetriBatched` 消费 LU，`CmatinvBatched` 消费原始矩阵且仅支持 `n≤32`。

完整步骤、示例及与实数接口 PR !116 的合入说明见[迁移指南](./zh/complex_solver_migration.md)。
`Sgetrf`、`Sgetri`、实数批量求逆接口和 `aclsolverDnCheevj` 使用 Device 列主序约定。旧接口 `aclsolverCheevj` 仍使用 Host 缓冲区，详见迁移指南。

### 单精度复数 Cholesky 接口（Ascend950）

| 接口 | 说明 |
| --- | --- |
| [aclsolverCpotrf_bufferSize](zh/cpotrf.md) | 查询分解工作区的复数元素数 |
| [aclsolverCpotrf](zh/cpotrf.md) | 原地 Cholesky 分解 |
| [aclsolverCpotrs](zh/cpotrs.md) | 因子只读，B 原地更新为解 |
| [aclsolverCpotri_bufferSize](zh/cpotri.md) | 查询求逆工作区的复数元素数 |
| [aclsolverCpotri](zh/cpotri.md) | 因子原地更新为逆矩阵的所选三角 |
| [aclsolverCpotrfBatched](zh/cpotrf_batched.md) | 批量分解，逐矩阵 info |
| [aclsolverCpotrsBatched](zh/cpotrs_batched.md) | 批量单右端项求解，info 为 Device int 数组（容量 `max(1, batchSize)`，只写首槽） |

上述接口使用 Device 列主序矩阵；主线 C++ `aclsolverCpotrf` 重载使用 Host 行主序矩阵。
完整参数及使用约束见[Cholesky 接口说明](zh/cholesky.md)和[两种分解接口的说明](zh/cpotrf.md)。

### 单精度实数 Cholesky 接口（Ascend950）

| 接口 | 说明 |
| --- | --- |
| [`aclsolverSpotrf`](zh/spotrf.md#ascend-950-接口) | Device 列主序单精度实数 Cholesky 分解 |
| [`aclsolverSpotrf_bufferSize`](zh/spotrf.md#函数原型) | Cholesky 分解 workspace 元素数查询 |
| [`aclsolverSpotrs`](zh/spotrs.md) | 基于 Cholesky 因子求解，因子只读 |
| [`aclsolverSpotri_bufferSize`](zh/spotri.md#函数原型) | 基于 Cholesky 因子求逆的 workspace 元素数查询 |
| [`aclsolverSpotri`](zh/spotri.md) | 原地输出逆矩阵的指定三角 |
| [`aclsolverSpotrfBatched`](zh/spotrf_batched.md) | Device 指针数组批量 Cholesky 分解 |
| [`aclsolverSpotrsBatched`](zh/spotrs_batched.md) | Device 指针数组批量求解，仅支持单 RHS |

### IRS 参数管理接口（Ascend 950PR/950DT）

| 接口 | 说明 |
| --- | --- |
| [`aclsolverDnIRSParamsCreate`](zh/irs_params_create.md) | 创建参数对象并设置默认值 |
| [`aclsolverDnIRSParamsDestroy`](zh/irs_params_destroy.md) | 释放参数对象 |
| [`aclsolverDnIRSParamsSetSolverPrecisions`](zh/irs_params_set_solver_precisions.md) | 设置主精度和最低精度，须在设置收敛容差前调用 |
| [`aclsolverDnIRSParamsSetRefinementSolver`](zh/irs_params_set_refinement_solver.md) | 设置迭代改进方法 |
| [`aclsolverDnIRSParamsSetTol`](zh/irs_params_set_tol.md) | 设置外层收敛容差 |
| [`aclsolverDnIRSParamsSetTolInner`](zh/irs_params_set_tol_inner.md) | 设置内层收敛容差 |
| [`aclsolverDnIRSParamsSetMaxIters`](zh/irs_params_set_max_iters.md) | 设置总迭代次数上限 |
| [`aclsolverDnIRSParamsSetMaxItersInner`](zh/irs_params_set_max_iters_inner.md) | 设置内层迭代次数上限 |
| [`aclsolverDnIRSParamsGetMaxIters`](zh/irs_params_get_max_iters.md) | 查询总迭代次数上限 |

### IRS 结果信息接口（Ascend 950PR/950DT）

| 接口 | 说明 |
| --- | --- |
| [`aclsolverDnIRSInfosCreate`](zh/irs_infos.md) | 创建 IRS 结果信息对象，初始迭代次数与上限为 0 |
| [`aclsolverDnIRSInfosDestroy`](zh/irs_infos.md) | 释放 IRS 结果信息对象 |
| [`aclsolverDnIRSInfosGetNiters`](zh/irs_infos.md) | 查询总迭代次数 |
| [`aclsolverDnIRSInfosGetOuterNiters`](zh/irs_infos.md) | 查询外层迭代次数 |
| [`aclsolverDnIRSInfosGetMaxIters`](zh/irs_infos.md) | 查询当次调用的迭代次数上限 |
| [`aclsolverDnIRSInfosRequestResidual`](zh/irs_infos.md) | 请求记录残差收敛历史 |
| [`aclsolverDnIRSInfosGetResidualHistory`](zh/irs_infos.md) | 查询残差历史指针，未请求时返回无效参数 |

## 状态码说明

`aclsolverStatus_t`（`cann_ops_solver_common.h`）为 `aclsolverStatus_t` 系接口的统一返回状态：

| 状态码 | 值 | 含义 |
|--------|:--:|------|
| `ACLSOLVER_STATUS_SUCCESS` | 0 | 执行成功 |
| `ACLSOLVER_STATUS_NOT_INITIALIZED` | 1 | aclsolver 库未初始化 |
| `ACLSOLVER_STATUS_ALLOC_FAILED` | 2 | 资源分配失败 |
| `ACLSOLVER_STATUS_INVALID_VALUE` | 3 | 传入了不支持的数值/非法参数 |
| `ACLSOLVER_STATUS_MAPPING_ERROR` | 4 | 内存空间访问失败 |
| `ACLSOLVER_STATUS_EXECUTION_FAILED` | 5 | 程序执行失败（含 kernel 下发失败） |
| `ACLSOLVER_STATUS_INTERNAL_ERROR` | 6 | aclsolver 内部操作失败 |
| `ACLSOLVER_STATUS_NOT_SUPPORTED` | 7 | 功能未实现/形状超上限 |
| `ACLSOLVER_STATUS_ARCH_MISMATCH` | 8 | 架构不匹配（如非 950 构建调用 950 专属接口） |
| `ACLSOLVER_STATUS_HANDLE_IS_NULLPTR` | 9 | handle 为空指针 |
| `ACLSOLVER_STATUS_INVALID_ENUM` | 10 | 传入了不支持的枚举值 |
| `ACLSOLVER_STATUS_UNKNOWN` | 11 | 后端返回了不支持的状态码 |
| `ACLSOLVER_STATUS_IRS_PARAMS_NOT_INITIALIZED` | 12 | IRS 参数对象为空 |
| `ACLSOLVER_STATUS_IRS_PARAMS_INVALID` | 13 | IRS 参数设置无效 |
| `ACLSOLVER_STATUS_IRS_OUT_OF_RANGE` | 14 | 迭代求精求解失败，原因由 `niter` 报告 |
| `ACLSOLVER_STATUS_IRS_INFOS_NOT_INITIALIZED` | 15 | IRS 结果信息对象为空 |

> 注意：`aclsolverCheevj` 与 `aclsolverSgetrs`/`Cgetrs` 等 Legacy 接口返回 `aclError`（ACL 错误域，如 `ACL_SUCCESS`/`ACL_ERROR_INVALID_PARAM`），与本表不同域。

> **开发参考**：[AscendC UB 向量原语对齐与整块写语义（Ascend 950 真机实测）](./zh/ascendc_ub_primitive_alignment_arch35.md)——32B 对齐静默重定位与整块写两类无告警静默写坏数据的原语行为。
