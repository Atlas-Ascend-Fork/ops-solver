# 快速入门：基于ops-solver仓

## 使用须知

本指南旨在帮助您快速上手CANN和`ops-solver`算子仓的使用。为方便快速了解算子开发全流程，将以**cmatinv_batched**算子为实践对象，算子源码统一存放于 `src/<算子名>/` 目录（如 `src/cmatinv_batched/`，包含 host 与 kernel 源文件），以下以 Ascend 950 硬件平台为例。

> **硬件支持范围**：教程使用的 `cmatinv_batched` 仅支持 Ascend 950 系列（已在 Ascend950PR 验证），Atlas A2/A3（910B/910C）等非 950 平台不支持，详见[CmatinvBatched 产品支持情况](zh/cmatinv_batched.md)。在 A2/A3 上编译可成功（编译期无告警），但运行时返回 `ACLSOLVER_STATUS_ARCH_MISMATCH`（status=8），**编译成功不代表样例可运行**。仓库内其他算子的支持范围各不相同，编译前请查阅对应算子文档的「产品支持情况」或[算子列表](api_list.md)。

1. **[环境准备](#环境准备)**：完成软件包安装和源码下载，此处不再赘述。快速入门场景下，**推荐使用能提供 Ascend 950 的 CANNLab、Docker 环境或匹配的手动安装环境**，安装操作简单。

   > **说明**：当前CANNLab或Docker环境默认最新商发版CANN包；如需体验master分支最新能力，可手动安装CANN包，注意软件与源码版本配套。

2. **[编译运行](#一编译运行)**：编译自定义算子包并安装，实现快速调用算子。

3. **[算子开发](#二算子开发)**：通过修改现有算子Kernel，体验开发、编译、验证的完整闭环。

4. **[算子调试](#三算子调试)**：掌握算子打印和性能采集方法。

## 环境准备

**[环境部署](zh/install/quick_install.md)**：完成软件包安装和源码下载。本指南后续构建命令固定使用 `--soc=ascend950`；环境部署文档中的 Docker 示例仅适用于 Atlas A2（910B，镜像 `9.0.0-910b`），不能直接用于这些 950 命令。若使用该 Docker 环境，应改用与 910B 和其 CANN 版本匹配的构建流程及 run 包名。

> **说明**：当前CANNLab或Docker环境默认最新商发版CANN包；如需体验master分支最新能力，可手动安装CANN包，注意软件与源码版本配套。

Python 依赖（`numpy`、`scipy` 等）用于测试数据生成与结果校验。请按[安装基础依赖](zh/install/quick_install.md#安装基础依赖)完成安装。使用虚拟环境时，在同一个已激活虚拟环境的终端中执行后续命令。

---

## 一、编译运行

本阶段目的是**快速体验项目标准流程**，验证环境能否成功进行算子源码编译、打包、安装和运行。

### 1. 编译库和cmatinv_batched测试

环境准备好后（注意软件与源码版本配套），进入环境并访问项目源码根目录，编译Solver库和指定算子的测试项目。

用 `--soc` 指定芯片，用 `--ops` 选择算子或测试套件。构建会包含公共代码、所选算子及其编译和测试依赖。例如，选择 `sgetri_batched` 会自动编入 `sgetri` 和 `sgetrf`，只构建 `sgetri_batched` 的测试。省略 `--ops` 时编译该芯片的完整库。

```bash
# 单算子
bash build.sh --ops=sgetrs --soc=ascend910b
# 多算子
bash build.sh --ops=sgetrs,cgetrs --soc=ascend910b
# 完整库
bash build.sh --soc=ascend910b
```

多个名称用逗号分隔。重复项自动去重，空项忽略。如果全部为空，脚本会在清理 `build/` 前退出。直接调用 CMake 时，可用 `-DSOLVER_OPS="sgetrs;cgetrs"` 选择库源码，单独设置 `TEST_NAMES` 仍只选择测试。

`--run` 可运行所选测试，`--pkg` 可打包所选库。**按需构建与全量构建使用相同的包名、库名和公共头文件**，链接时只能调用库中实际编入的接口。如需发布完整包，请省略 `--ops`。以下命令打包 `cmatinv_batched`。

```bash
bash build.sh --pkg --soc=ascend950 --ops=cmatinv_batched
```

若提示如下信息，说明编译成功。
```bash
Self-extractable archive "cann-950-ops-solver_9.0.0_linux-x86_64.run" successfully created.
```
编译成功后，run包存放于项目根目录的build_out目录下。

> **说明**：run包实际命名规则为 `cann-<SOC短名>-ops-solver_<版本>_linux-<架构>.run`，SOC短名由编译时指定的 `--soc` 决定（如 ascend950 对应 `950`、ascend910b 对应 `910b`），架构为当前系统 `uname -m` 输出。

### 2. 安装Solver算子包

> **说明**：run包必须通过`--install`参数执行安装，不带参数仅显示帮助信息不会安装。可通过`--install-path=<路径>`指定安装目录，默认安装路径：root用户为`/usr/local/Ascend`，普通用户为`~/Ascend`。
```bash
ARCH=$(uname -m)
./build_out/cann-950-ops-solver_9.0.0_linux-${ARCH}.run --install --quiet
```

卸载使用同一 run 包的 `--uninstall` 参数，默认路径行为与安装一致（root 用户 `/usr/local/Ascend`、普通用户 `~/Ascend`），与上方安装示例配套时无需传参：
```bash
ARCH=$(uname -m)
./build_out/cann-950-ops-solver_9.0.0_linux-${ARCH}.run --uninstall --quiet
```
仅当安装时显式指定了 `--install-path=<路径>`，卸载才需要传入同一路径（如 `--install-path=/opt/MyAscend`），否则卸载会在默认路径找不到本包清单。
卸载仅移除本包安装的头文件（`cann_ops_solver*.h`）、`libops_solver*.so` / `libcholesky_simt*.so` 库文件与 `share/info/ops_solver` 元数据（version.info、install.sh、help.info），不影响 CANN toolkit 与驱动。

安装后，用户工程按以下布局消费（以默认路径为例）：

- 头文件：`/usr/local/Ascend/cann/include/cann_ops_solver.h`、`cann_ops_solver_common.h`（编译加 `-I/usr/local/Ascend/cann/include`）；
- 主库为 `/usr/local/Ascend/cann/lib64/libops_solver.so`。Ascend 950 构建包含实数 Cholesky 内核时，同目录下还有主库依赖的 `libcholesky_simt.so`。
- 运行时库查找：`export LD_LIBRARY_PATH=/usr/local/Ascend/cann/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}`（或使用 rpath）。

如果主库依赖 `libcholesky_simt.so`，GNU ld 可能无法通过 `-L/usr/local/Ascend/cann/lib64 -lops_solver` 找到间接依赖，报错包含
`libcholesky_simt.so, needed by libops_solver.so, not found` 与 `undefined reference to Cholesky::...`。
须再用 `-Wl,-rpath-link` 指明安装目录与 CANN 的 `lib64`（主库依赖的 `libascendcl.so` / `libruntime.so` 等也在其中），`ASCEND_HOME_PATH` 为 CANN 安装目录：

```bash
g++ -std=c++17 sample.cpp \
    -I/usr/local/Ascend/cann/include -I"${ASCEND_HOME_PATH}/include" \
    -L/usr/local/Ascend/cann/lib64 -L"${ASCEND_HOME_PATH}/lib64" -lops_solver -lascendcl \
    -Wl,-rpath-link,/usr/local/Ascend/cann/lib64:"${ASCEND_HOME_PATH}/lib64"
```

### 3. 快速验证：运行算子样例

通用的运行命令格式：`bash build.sh --soc=${soc_version} --ops=<算子名> --run`。

以cmatinv_batched算子为例，运行该样例验证算子功能是否正常。

以下命令会自动生成测试数据，再运行测试并验证结果。默认生成两组 3×3 矩阵，与测试程序的默认参数一致。

```bash
bash build.sh --soc=ascend950 --ops=cmatinv_batched --run
```
预期输出包括 step 1 的数据生成提示和 step 3 的 `[Success]`/`[PASS]` 结论，表明构建目录中的算子库已通过样例校验（完整输出见下文「运行结果示例」）。`--run` 优先从 `build/` 加载本次编译的库。验证上一步安装的 run 包时，按「安装Solver算子包」中的说明，为用户工程配置安装目录下的头文件、链接库和运行时搜索路径，再运行该工程。

> **Test Summary 三态语义**：`--run` 结束时输出 Passed / Failed / **Skipped** 三行汇总——
> - **Passed**：测试二进制执行且结果校验通过；
> - **Failed**：测试二进制执行失败、结果校验未过，或应生成的测试二进制缺失；
> - **Skipped**：当前 SoC 不满足该算子测试的构建条件——与当前 SoC 不匹配、且**既没有 `st/cases.json` 也没有 `run_tests.sh`** 的测试套件（如 `tests/cholesky` 数据脚本套件）有 configure 期 WARNING 门控（`<op>_test` 不生成，`--run` 记 Skipped）。声明式冒烟套件（带 `st/cases.json`）统一走公共 runner：SoC 不匹配时由 `requires_arch` 在执行期跳过（输出 `[INFO] ... skip.`、退出码 0），`--run` 汇总记 **Passed**——不出现在 Skipped 中，但也没有执行任何用例。采用数据脚本的算子缺少生成或校验脚本时记 Skipped。若预期生成的测试二进制缺失，且 configure 没有对应的 SoC 跳过提示，则记 Failed，命令退出码为 1。**例外**：`cgeqrf`、`cungqr`、`cunmqr`、`ccgels`、`complex_qr` 提供 `run_tests.sh`，非 950 SoC 上由它执行 Host 侧 ABI 桩检查（`*_arch_mismatch`），退出码 0 即记 **Passed**，不会出现在 Skipped 中。其余非 950 SoC 上 950 专属算子的测试、非 ascend910 SoC（含 ascend950 与 ascend310p）上 A2/A3 legacy 算子的测试被跳过均属预期行为（库中的算子 API 仍可链接调用，非支持平台返回 `ARCH_MISMATCH` 或对应运行时错误），详见上方「各 SoC 的算子覆盖概览」与各算子文档的「产品支持情况」。

> **提示**：若已完成编译且仅需重新验证功能，可直接运行已编译的二进制文件，无需再次编译。编译完成后，测试二进制文件位于`build/tests/<算子名>/<算子名>_test`。
>
> 注意：`bash build.sh --run` 在测试结束后会清理生成的测试数据（旧式套件位于 `tests/<算子名>/data/`，声明式冒烟套件位于 `tests/<算子名>/assets/data/`，均含 input/output/golden），直接运行二进制前需先按下例重新生成（参数需与测试用例的调用参数一致；测试数据生成与校验脚本依赖 numpy/scipy，首次执行前请完成[环境准备](#环境准备)中的 Python 依赖安装）：
>
> ```bash
> python3 tests/sgetrf/data/gen_data.py 32 32
> LD_LIBRARY_PATH=build${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH} ./build/tests/sgetrf/sgetrf_test
> ```
>
> 已迁入声明式冒烟框架的算子（`tests/<算子名>/st/cases.json`，如 spotrf、cpotrf/cpotrs/cpotri 族、sgetrs/cgetrs、cgetrf、求逆族 cgetri/cgetri_batched/cmatinv_batched/sgetri）无需手工造数：生成、执行与精度判定统一由公共 runner 完成，直接运行二进制前先执行 `python3 tests/common/solver_smoke/runner.py --op <算子名> --build build --soc <SoC>`（或在仓库根目录重跑 `bash build.sh --run`）。
>
> 库产物不携带 RPATH/RUNPATH。直接运行测试二进制时，请像 `bash build.sh --run` 一样设置 `LD_LIBRARY_PATH=build${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}`，确保加载本次构建的主库及其依赖（如 Ascend 950 上的 `libcholesky_simt.so`）。
>
> 测试二进制的首参数是**设备号**（默认 0，见"常见问题排查"的设备检查清单）：
> 参数依次为 `设备号、矩阵阶数 n、批量大小 batch`，后两个需与造数输入（声明式套件即
> `st/cases.json` 用例的 `矩阵阶数、批量大小`，由 runner 按 `argv` 模板传入）保持一致。
> 只传形状（如 `cmatinv_batched_test 4 8`）会把
> 阶数当成设备号，导致打开设备失败或在错误设备上以错位参数运行。

## 二、算子开发

以下为从零开发一个 Solver 算子的完整流程，完整步骤见文末[算子开发实例](#算子开发实例)（含算子功能、修改文件、新增文件、Solver 算子实现与调测脚本示例）。

## 三、算子调试

### 1. 打印

在Kernel代码中使用`AscendC::PRINTF`进行调试打印：该接口支持打印Scalar类型数据（如整数、字符型、布尔型等），Vector/Cube Kernel 均可用；打印Tensor内容请使用`DumpTensor`，SIMT Kernel（`__simt_vf__`）请使用`AscendC::Simt::PRINTF`。编译运行后可在CANN日志（plog）中查看输出，详见[《Ascend C API》](https://hiascend.com/document/redirect/CannCommunityAscendCApi)中"算子调测API"。

### 2. 性能采集

使用msprof工具进行性能采集，具体参考[CANN性能采集文档](https://www.hiascend.com/document/detail/zh/canncommercial/700/inferapplicationdev/aclcppdevg/aclcppdevg_0000.html)。

## 四、常见问题排查

### 1. 样例失败如何定位

运行算子样例（`bash build.sh --soc=<soc> --ops=<op> --run` 或直接执行 `build/tests/<op>/<op>_test`）失败时，按以下顺序定位：

1. 先看退出时打印的错误码，对照下方"常见错误码"表；
2. 设备类错误先检查环境（见"设备检查清单"）；
3. 打开 CANN 日志重跑，获取设备侧详细报错（见"打开 CANN 日志"）；
4. 仍未定位时，将完整错误码与日志提交到 [Issues](https://gitcode.com/cann/ops-solver/issues)。

**常见错误码**：

| 错误码 | 宏定义 | 含义 | 定位建议 |
| --- | --- | --- | --- |
| 107001 | ACL_ERROR_RT_INVALID_DEVICEID | 设备号无效 | 见下方"设备检查清单"，通常是设备不可见或设备号不存在 |
| 107000 | ACL_ERROR_RT_PARAM_INVALID | 运行时参数无效 | 检查 API 入参 |
| 100000 | ACL_ERROR_INVALID_PARAM | 接口参数非法 | 对照算子文档的"约束"（如 getri 族要求 0 ≤ n ≤ 4096，getrs 族要求 n、nrhs ∈ [1, 8192]） |
| 507015 | ACL_ERROR_RT_AICORE_EXCEPTION | AI Core 执行异常（kernel 越界等） | 打开 plog 查看设备侧根因；确认输入满足算子约束 |
| 507057 | ACL_ERROR_RT_SUSPECT_REMOTE_ERROR | 疑似远端错误（通常是其他根因的伴随错误） | 在 plog 中找**最早出现**的根因错误（常见伴随 507015） |

上表是 A2/A3 旧版接口（返回 `aclError`）的运行时错误码。本文快速验证所用的 `aclsolverCmatinvBatched` 等 Ascend 950 C API 返回的是 `aclsolverStatus_t`（`include/cann_ops_solver_common.h`），按下表对照：

| 返回值 | 数值 | 含义 | 定位建议 |
| --- | --- | --- | --- |
| `ACLSOLVER_STATUS_SUCCESS` | 0 | 已提交（不代表异步数值计算成功） | 同步 stream 后再读输出与 info |
| `ACLSOLVER_STATUS_NOT_INITIALIZED` | 1 | 句柄为空（复数 Cholesky 族）或库未初始化 | 检查 `aclsolverCreate` 与句柄生命周期 |
| `ACLSOLVER_STATUS_ALLOC_FAILED` | 2 | 内部缓冲区/工作区分配失败 | 检查 Device/Host 内存与 workspace 查询结果 |
| `ACLSOLVER_STATUS_INVALID_VALUE` | 3 | 参数不满足约束，或 info 的设备范围校验未通过 | 对照算子文档「参数说明」「约束」；执行入口另看 info 负编号 |
| `ACLSOLVER_STATUS_MAPPING_ERROR` | 4 | Host/Device 内存拷贝或设备内存访问失败 | 检查指针是否为可访问的 Device 内存、容量是否足够、是否已释放；打开 plog 查看设备侧根因 |
| `ACLSOLVER_STATUS_EXECUTION_FAILED` | 5 | 线程级启动错误 | 打开 plog 查看设备侧根因；确认输入满足算子约束 |
| `ACLSOLVER_STATUS_INTERNAL_ERROR` | 6 | 指针属性/区间查询等内部操作失败 | 检查指针是否为可访问的 Device 内存、容量是否足够 |
| `ACLSOLVER_STATUS_NOT_SUPPORTED` | 7 | 当前接口不支持所传的配置组合（形状、数据类型等） | 对照算子文档「约束」与「产品支持情况」，核对 shape/dtype 等取值 |
| `ACLSOLVER_STATUS_ARCH_MISMATCH` | 8 | 当前库非 Ascend 950 构建，或 SoC 不匹配该接口 | 核对 `--soc` 与「各 SoC 的算子覆盖概览」 |
| `ACLSOLVER_STATUS_HANDLE_IS_NULLPTR` | 9 | 句柄为空（实数族与 LU/QR 族） | 检查 `aclsolverCreate` 与句柄生命周期 |
| `ACLSOLVER_STATUS_INVALID_ENUM` | 10 | 传入了不支持的枚举值（预留：当前实现未返回） | 核对 uplo/trans/jobz/side 等枚举参数取值 |
| `ACLSOLVER_STATUS_UNKNOWN` | 11 | 后端返回了未定义的状态码（预留：当前实现未返回） | 打开 plog 查看设备侧根因，并附完整日志向社区反馈 |
| `ACLSOLVER_STATUS_IRS_PARAMS_NOT_INITIALIZED` | 12 | IRS 参数对象为空 | 检查 [`aclsolverDnIRSParamsCreate`](zh/irs_params_create.md) 是否成功，确认对象仍然有效 |
| `ACLSOLVER_STATUS_IRS_PARAMS_INVALID` | 13 | IRS 参数设置无效 | 检查[迭代改进方法](zh/irs_params_set_refinement_solver.md)，确认[内层上限](zh/irs_params_set_max_iters_inner.md)不超过[总上限](zh/irs_params_set_max_iters.md) |
| `ACLSOLVER_STATUS_IRS_OUT_OF_RANGE` | 14 | 迭代求精求解失败 | 查看 `niter` 和 `dinfo` 报告的原因，见 [CCgesv](zh/ccgesv.md) |
| `ACLSOLVER_STATUS_IRS_INFOS_NOT_INITIALIZED` | 15 | IRS 结果信息对象为空 | 检查 [`aclsolverDnIRSInfosCreate`](zh/irs_infos.md) 是否成功，确认对象仍然有效 |

若设置 IRS 外层或内层容差时返回 `ACLSOLVER_STATUS_INVALID_VALUE`（3），请先通过 [`aclsolverDnIRSParamsSetSolverPrecisions`](zh/irs_params_set_solver_precisions.md) 将主精度设为实数或复数的 32F 或 64F。

各接口的完整返回值见对应算子页「返回值」与 [Cholesky 公共约定](zh/cholesky.md#接口公共约定)。

**设备检查清单**（107001 等设备类错误）：

- 执行 `npu-smi info`：能否看到芯片？看不到说明驱动未加载或容器未映射设备；
- 容器场景：启动容器时需映射设备，可参考[环境部署](zh/install/quick_install.md)中 docker run 示例的 `--device=/dev/davinci*` 等参数；
- 确认设备号：样例默认使用 device 0，若实际设备号不是 0，可在测试命令后追加设备号（如 `./build/tests/cmatinv_batched/cmatinv_batched_test 1`），或通过 `ASCEND_RT_VISIBLE_DEVICES` 指定可见设备；
- 确认驱动与 CANN 包版本配套（`cat /usr/local/Ascend/driver/version.info`）。

### 2. --soc 应该填什么

`--soc` 取值必须与硬件平台匹配，可用 `npu-smi info` 查看芯片型号后对照下表（未指定 `--soc` 时默认 `ascend910b`）：

| 硬件平台 | --soc 取值 |
| --- | --- |
| Atlas A3 训练系列/推理系列（Ascend 910C，型号如 Ascend910_93xx） | `ascend910_93` |
| Atlas A2 训练系列/推理系列（Ascend 910B，型号如 Ascend910Bxx） | `ascend910b` |
| Ascend 950 系列（型号如 Ascend950PR_/Ascend950DT_） | `ascend950` |
| Atlas 200I/500 A2 推理产品（Ascend 310P） | `ascend310p` |

### 各 SoC 的算子覆盖概览

（详细口径以各算子文档的「产品支持情况」为准）

| --soc | 算子覆盖 |
| --- | --- |
| `ascend950` | arch35 契约算子（复数 Cholesky/LU/QR、实数/复数 Jacobi SVD、实数 LU/QR、[syevj](zh/syevj.md)、[syevj_batched](zh/syevj_batched.md)、`tests/cholesky` 覆盖的 Spotrf 950 接口等）；arch22 legacy 算子（sgetrs、cgetrs、`tests/spotrf` 的 legacy 接口、cheevj）的冒烟套件均为声明式（`st/cases.json`，`requires_arch: ["arch22"]`），`--run` 时由公共 runner 按 `requires_arch` 在执行期跳过（输出 `[INFO] ... skip.`、退出码 0），汇总记 **Passed**——这些 legacy 接口在 950 上不受支持，没有执行任何 legacy 用例 |
| `ascend910b` / `ascend910_93` | arch22 契约算子（sgetrs、cgetrs、spotrf A2/A3 legacy 接口、cheevj 等；`tests/spotrf` 冒烟套件 `requires_arch: ["arch22"]`）；arch35 专属算子中声明式套件（复数 Cholesky/LU/QR、批量求逆、sgetri 等，`st/cases.json` 的 `requires_arch`）与非声明式的包运行器算子在 `--run` 时均被跳过且退出码 0，汇总记 **Passed**（`tests/cholesky` 数据脚本套件经 configure 门控记 Skipped；库中的算子 API 构建为 unsupported 桩，直接调用返回 `ARCH_MISMATCH`）。例外是 `cgeqrf`、`cungqr`、`cunmqr`、`ccgels`、`complex_qr`：其 `run_tests.sh` 在非 950 下执行 Host 侧 ABI 桩检查（`*_arch_mismatch`），退出码 0 即记 **Passed** |
| `ascend310p` | `build.sh` 接受该取值（Atlas 200I/500 A2 推理，dav-2002），但**当前没有任何算子页声明支持该平台**（各算子页「产品支持情况」对 Atlas 200I/500 A2 均为 ×），A2/A3 契约算子在此不受支持，请勿把 310P 当作 A2/A3 算子平台选用；`--run` 时声明式套件（带 `st/cases.json`）的算子由 runner 按 `requires_arch` 跳过（退出码 0，记 **Passed**），`tests/cholesky` 数据脚本套件等**既无 `st/cases.json` 也无 `run_tests.sh`** 的测试经 configure 门控记 **Skipped**（#742），`cgeqrf`、`cungqr`、`cunmqr`、`ccgels`、`complex_qr` 的 `run_tests.sh` 则执行 Host 侧 ABI 桩检查并记 **Passed**；上述套件在 310p 上的跳过均属预期行为 |

**说明**：初代 Ascend 910A（Ascend910A/PremiumA/ProA 等）不在当前支持列表中；完整支持列表见 `build.sh` 中 `SUPPORT_COMPUTE_UNIT_SHORT`。若 `npu-smi info` 显示的型号不在上表覆盖范围内，可在 [CANN 官网下载中心](https://www.hiascend.com/cann/download) 的产品列表中确认产品系列，再对照 `build.sh` 的支持前缀选择 `--soc` 取值。

### 3. 打开 CANN 日志

样例只打印错误码、无法定位时，打开日志后重跑：

```bash
export ASCEND_GLOBAL_LOG_LEVEL=1        # 0=DEBUG 更详细，1=INFO，2=WARN，3=ERROR
export ASCEND_SLOG_PRINT_TO_STDOUT=1    # 日志直接打印到终端
LD_LIBRARY_PATH=build${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH} ./build/tests/<op>/<op>_test
```

> **说明**：设置 `ASCEND_SLOG_PRINT_TO_STDOUT=1` 后日志只输出到终端，不再写入 plog 文件；如需查看落盘的 plog 文件，请去掉该变量后重跑。

plog 文件按类别落盘在 `~/ascend/log` 下（root 用户为 `/root/ascend/log`），按时间排序查看最新文件，重点关注**第一条** ERROR 记录：

- `run/plog`：运行日志，默认记录；
- `debug/plog`：调试日志，记录等级由 `ASCEND_GLOBAL_LOG_LEVEL` 控制（如 1 记录 INFO 及以上，0 记录 DEBUG 及以上）。

---

## 算子开发实例

我们以CmatinvBatched算子（批量复数矩阵求逆算子）为例，说明基于Solver库开发一个算子的主要流程。
> **注意**：CmatinvBatched 现行契约以 `include/cann_ops_solver.h` 为准：返回 `aclsolverStatus_t`，`A`/`Ainv` 为 Device 侧指针数组（`const aclFloatComplex* const A[]`），`n` 取值范围 [0, 32]，超出范围直接返回参数错误、**不会**转发 CgetriBatched。本节保留接口新增的流程演示，文中出现的旧原型与旧约束请以现行头文件契约为准。
> **注意**：「Solver算子实现」Host/Kernel 两节的代码是演示开发流程的简化教学实现，与当前 `src/cmatinv_batched/` 下的真实文件（社区优化后的版本：Host 为 ComplexSolver 框架的参数校验薄封装，Kernel 为 `complex_matinv` 系列内核，见 [CmatinvBatched 文档](zh/cmatinv_batched.md)）没有逐行对应关系；学习流程用本节，对照源码请以仓内实现为准。


## 算子功能

计算批量复数矩阵的逆矩阵。

**计算公式：**
$
A^{-1}A = I
$

其中 $A$ 为 $n \times n$ 阶非奇异复数方阵，$I$ 为 $n$ 阶单位矩阵。

**参数说明：**
- `n`: 单个矩阵A的行数/列数（方阵）
- `A`: 输入的批量复数矩阵，shape为 [batchSize, n, n]
- `Ainv`: 输出的逆矩阵，shape为 [batchSize, n, n]
- `batchSize`: 批量矩阵的数量

**算子约束：**
- 0 ≤ n ≤ 32（超界返回参数错误，不转发 CgetriBatched）
- batchSize ≥ 0；逐矩阵状态 info 由 Device 侧数组回写

**示例：**
输入"A"为：
```
[2-2i, 1-i, 1-i, 1-i
 1-i, 2-2i, 1-i, 1-i
 1-i, 1-i, 2-2i, 1-i
 1-i, 1-i, 1-i, 2-2i]

[3-3i, 1-i, 1-i, 1-i
 1-i, 3-3i, 1-i, 1-i
 1-i, 1-i, 3-3i, 1-i
 1-i, 1-i, 1-i, 3-3i]
```

输入"n"为：4
输入"batchSize"为：2

调用"aclsolverCmatinvBatched"算子后，输出"Ainv"为：
```
[0.4+0.4i, -0.1-0.1i, -0.1-0.1i, -0.1-0.1i
 -0.1-0.1i, 0.4+0.4i, -0.1-0.1i, -0.1-0.1i
 -0.1-0.1i, -0.1-0.1i, 0.4+0.4i, -0.1-0.1i
 -0.1-0.1i, -0.1-0.1i, -0.1-0.1i, 0.4+0.4i]

[0.208+0.208i, -0.0417-0.0417i, -0.0417-0.0417i, -0.0417-0.0417i
 -0.0417-0.0417i, 0.208+0.208i, -0.0417-0.0417i, -0.0417-0.0417i
 -0.0417-0.0417i, -0.0417-0.0417i, 0.208+0.208i, -0.0417-0.0417i
 -0.0417-0.0417i, -0.0417-0.0417i, -0.0417-0.0417i, 0.208+0.208i]
```

## 修改文件

- 在`include`目录下的`cann_ops_solver.h`文件中新增以下算子接口原型：

    ```c++
    aclsolverStatus_t aclsolverCmatinvBatched(aclsolverHandle_t handle, int n, const aclFloatComplex* const A[],
                                          int lda, aclFloatComplex* const Ainv[], int lda_inv, int* info,
                                          int batchSize);
    ```

## 新增文件

- 在`src`目录下新增目录`cmatinv_batched`，该目录下主要存放CmatinvBatched算子的源代码，目录结构如下：

    ```txt
    cmatinv_batched
    ├── cmatinv_batched_host.cpp
    └── cmatinv_batched_kernel.cpp
    ```

- 在`test`目录下新增目录`cmatinv_batched`，该目录下主要存放CmatinvBatched算子的测试代码，目录结构如下：

    ```txt
    cmatinv_batched
    ├── st
    |    ├── cases.json
    |    └── golden.py
    ├── cmatinv_batched_test.cpp
    ├── CMakeLists.txt
    └── README.md
    ```

    冒烟用例走声明式框架（见下文「算子测试用例补充」）：`st/cases.json` 声明用例与精度判据，`st/golden.py` 构造 CPU 侧输入，公共 runner `tests/common/solver_smoke/runner.py` 负责生成、执行与比对，测试数据落在 `assets/data/`（未追踪）。

- 在`docs/zh`目录下新增算子说明文档`cmatinv_batched.md`。

## Solver算子实现

CmatinvBatched算子实现主要包括：host侧实现和kernel侧实现。其中算子采用Kernel直调方式实现，Kernel直调算子开发流程可访问[Kernel直调算子开发-昇腾社区](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/900beta2/opdevg/Ascendcopdevg/atlas_ascendc_10_0056.html)查看。

### Host侧开发

host侧负责参数校验、数据准备、Tiling计算和内存管理。Tiling开发的核心概念：`TilingData`、`Workspace`等，可访问[术语表-昇腾社区](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/900beta2/opdevg/Ascendcopdevg/atlas_ascendc_10_00013.html)查看。

#### cmatinv_batched_host.cpp

文件路径：`src/cmatinv_batched/cmatinv_batched_host.cpp`
主要功能：参数校验、数据准备、Tiling计算和内存管理。

```c++
#include <cstdint>
#include <iostream>
#include <complex>
#include <vector>
#include <algorithm>
#include <iterator>
#include <securec.h>
#include "acl/acl.h"
#include "tiling/platform/platform_ascendc.h"
#include "cann_ops_solver.h"
#include "../utils/assert.h"

#define GM_ADDR uint8_t*

// 声明kernel函数
extern void cmatinv_batched_kernel_do(GM_ADDR dA, GM_ADDR dUniReal,
                                      GM_ADDR dUniImag, GM_ADDR dOffset,
                                      GM_ADDR dAinv, GM_ADDR workSpace,
                                      GM_ADDR tilingGm, uint32_t numBlocks,
                                      void *stream);

// 常量定义
static constexpr uint32_t COMPLEX_ELENUM = 2;
static constexpr uint32_t MAX_CORE_CNT = 40;
static constexpr uint32_t WORKSPACE_SIZE = 16 * 1024 * 1024;
static constexpr int32_t MATRIX_SHAPE_LIMIT = 32;
static constexpr int32_t MAX_MATRIX_SHAPE = 256;
static constexpr int32_t MAX_MATRIX_BATCH = 3000;
static constexpr int64_t DTYPE_COMPLEX64 = 1;
static constexpr int ELEMENT_NUM_PER_BLOCK = 8;
static constexpr int ELEMENT_NUM_PER_REPEAT = 64;
static constexpr uint32_t BASE_COMPLEX64_NUM = 8192; // 64kb / 8b
static constexpr uint32_t MAX_COMPUTE_NUM = 128; // max compute num per repeat

// Tiling数据结构
struct CmatinvBatchedTilingData {
    uint32_t dtype;              // 数据类型，1表示COMPLEX64
    uint32_t n;                  // 矩阵维度
    uint32_t startOffset[40];    // 每个核心的起始偏移量
    uint32_t calNum[40];         // 每个核心需要计算的矩阵数量
};

// 计算Tiling数据，将批量矩阵均匀分配到多个AI核心上并行处理
CmatinvBatchedTilingData CalTilingData(uint32_t vecCoreNum, uint32_t dtype, uint32_t n, uint32_t batchSize)
{
    CmatinvBatchedTilingData tilingData;
    // 限制核心数最多为40
    if (vecCoreNum == 0) {
        vecCoreNum = 1;
    }
    vecCoreNum = vecCoreNum > MAX_CORE_CNT ? MAX_CORE_CNT : vecCoreNum;
    vecCoreNum = (vecCoreNum == 0) ? 1 : vecCoreNum;

    // 初始化tiling数据
    for (uint32_t i = 0; i < MAX_CORE_CNT; i++) {
        tilingData.startOffset[i] = 0;
        tilingData.calNum[i] = 0;
    }

    // 计算每个核心处理的矩阵数量
    uint32_t matPerCore = batchSize / vecCoreNum;
    uint32_t remainMatNum = batchSize % vecCoreNum;

    if (matPerCore == 0) {
        // 如果矩阵数量少于核心数，每个矩阵分配给一个核心
        for (uint32_t i = 0; i < remainMatNum; i++) {
            tilingData.calNum[i] = 1;
            tilingData.startOffset[i] = i * n * n * COMPLEX_ELENUM;
        }
    } else {
        // 均匀分配矩阵到各个核心
        uint32_t currComputeNum;
        uint32_t currOffset = 0;
        for (uint32_t i = 0; i < vecCoreNum; i++) {
            if (i < remainMatNum) {
                currComputeNum = matPerCore + 1;
            } else {
                currComputeNum = matPerCore;
            }
            tilingData.calNum[i] = currComputeNum;
            tilingData.startOffset[i] = currOffset;
            currOffset += currComputeNum * n * n * COMPLEX_ELENUM;
        }
    }
    tilingData.dtype = dtype;
    tilingData.n = n;

    return tilingData;
}

// 注：以下为该接口早期的实现示意（含已废弃的 CgetriBatched 转发路径）；现行实现基于 ComplexSolver 框架，契约以 include/cann_ops_solver.h 为准。
aclError aclsolverCmatinvBatched(aclsolverHandle_t handle, const int64_t n, std::complex<float> *A,
                                 const int64_t lda, std::complex<float> *Ainv,
                                 const int64_t lda_inv, int32_t *info,
                                 int64_t batchSize) {
    // 获取handle绑定的stream
    aclrtStream stream = nullptr;
    if (handle != nullptr) {
        aclsolverGetStream(handle, &stream);
    }

    if (n > MATRIX_SHAPE_LIMIT) {
        LOG_PRINT("CmatinvBatched only supports n ≤ 32. For n > 32, use CgetriBatched instead.\n");
        return aclsolverCgetriBatched(handle, n, A, lda, Ainv, lda_inv, info, batchSize);
    }

    // 获取设备核心数量，此处获取cube核，GetCoreNumAiv可以获取vector核
    auto ascendcPlatform = platform_ascendc::PlatformAscendCManager::GetInstance();
    uint32_t numBlocks = 0;
    if (ascendcPlatform != nullptr) {
        numBlocks = ascendcPlatform->GetCoreNumAic();
    }

    // 参数校验
    SOLVER_ECHECK(n > 0 && batchSize > 0, "CmatinvBatched get n <= 0 || batchSize <= 0.", ACL_ERROR_INVALID_PARAM);
    SOLVER_ECHECK(n <= MAX_MATRIX_SHAPE && batchSize <= MAX_MATRIX_BATCH,
                  "CmatinvBatched get n <= 256 || batchSize <= 3000.",
                  ACL_ERROR_INVALID_PARAM);

    // 算子kernel计算所需辅助参数计算
    uint32_t N = static_cast<uint32_t>(n);
    uint32_t alignedN = (N + (ELEMENT_NUM_PER_BLOCK - 1)) / ELEMENT_NUM_PER_BLOCK * ELEMENT_NUM_PER_BLOCK;

    uint32_t computeNumPerRepeat = BASE_COMPLEX64_NUM / (N * alignedN);
    computeNumPerRepeat = std::min(computeNumPerRepeat, MAX_COMPUTE_NUM);
    computeNumPerRepeat = computeNumPerRepeat / ELEMENT_NUM_PER_BLOCK * ELEMENT_NUM_PER_BLOCK;

    // 准备单位矩阵数据
    std::vector<float> uniMatRealData(N * alignedN, 0.0f);
    std::vector<float> uniMatImagData(N * alignedN, 0.0f);
    for (uint32_t rowIdx = 0; rowIdx < N; rowIdx++) {
        for (uint32_t colIdx = 0; colIdx < alignedN; colIdx++) {
            if (rowIdx == colIdx) {
                uniMatRealData[alignedN * rowIdx + colIdx] = 1.0f;
            } else {
                uniMatRealData[alignedN * rowIdx + colIdx] = 0.0f;
            }
            uniMatImagData[alignedN * rowIdx + colIdx] = 0.0f;
        }
    }

    std::vector<float> uniBatchRealData(N * alignedN * computeNumPerRepeat, 0.0f);
    std::vector<float> uniBatchImagData(N * alignedN * computeNumPerRepeat, 0.0f);
    errno_t rc;
    for (uint32_t i = 0; i < computeNumPerRepeat; i++) {
        rc = memcpy_s(static_cast<float *>(uniBatchRealData.data() + N * alignedN * i),
            N * alignedN * sizeof(float), uniMatRealData.data(), N * alignedN * sizeof(float));
        SOLVER_ECHECK(rc == EOK, "Repeat uniMatRealData by memcpy_s failed.", ACL_ERROR_INTERNAL_ERROR);
        rc = memcpy_s(static_cast<float *>(uniBatchImagData.data() + N * alignedN * i),
            N * alignedN * sizeof(float), uniMatImagData.data(), N * alignedN * sizeof(float));
        SOLVER_ECHECK(rc == EOK, "Repeat uniMatImagData by memcpy_s failed.", ACL_ERROR_INTERNAL_ERROR);
    }

    uint32_t offsetSize = N * alignedN * computeNumPerRepeat * 2;
    offsetSize = (offsetSize + (ELEMENT_NUM_PER_REPEAT - 1)) / ELEMENT_NUM_PER_REPEAT * ELEMENT_NUM_PER_REPEAT;
    std::vector<uint32_t> offsetData(offsetSize, 0);
    uint32_t k = 0;
    uint32_t realBase = 0;
    uint32_t imagBase = 32 * 1024;
    for (uint32_t batchIdx = 0; batchIdx < computeNumPerRepeat; batchIdx++) {
        for (uint32_t rowIdx = 0; rowIdx < N; rowIdx++) {
            for (uint32_t colIdx = 0; colIdx < N; colIdx++) {
                offsetData[k++] = realBase + sizeof(uint32_t) * (batchIdx * alignedN * N + alignedN * rowIdx + colIdx);
                offsetData[k++] = imagBase + sizeof(uint32_t) * (batchIdx * alignedN * N + alignedN * rowIdx + colIdx);
            }
        }
    }

    // 分配设备内存
    uint8_t *d_A = nullptr;
    uint8_t *d_Ainv = nullptr;
    uint8_t *d_info = nullptr;
    uint8_t *d_UniReal = nullptr;
    uint8_t *d_UniImag = nullptr;
    uint8_t *d_Offset = nullptr;

    auto sizeA = batchSize * n * n * sizeof(std::complex<float>);
    auto sizeAinv = batchSize * n * n * sizeof(std::complex<float>);
    auto sizeinfo = batchSize * sizeof(int32_t);
    auto sizeUniReal = N * alignedN * computeNumPerRepeat * sizeof(float);
    auto sizeUniImag = N * alignedN * computeNumPerRepeat * sizeof(float);
    auto sizeOffset = offsetSize * sizeof(uint32_t);

    CHECK_ACLRT(aclrtMalloc((void **)&d_A, sizeA, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACLRT(aclrtMalloc((void **)&d_Ainv, sizeAinv, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACLRT(aclrtMalloc((void **)&d_info, sizeinfo, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACLRT(aclrtMalloc((void **)&d_UniReal, sizeUniReal, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACLRT(aclrtMalloc((void **)&d_UniImag, sizeUniImag, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACLRT(aclrtMalloc((void **)&d_Offset, sizeOffset, ACL_MEM_MALLOC_HUGE_FIRST));

    // 拷贝数据到Device
    uint8_t *hostA = reinterpret_cast<uint8_t *>(A);
    uint8_t *hostAinv = reinterpret_cast<uint8_t *>(Ainv);
    uint8_t *hostinfo = reinterpret_cast<uint8_t *>(info);
    uint8_t *hostUniReal = reinterpret_cast<uint8_t *>(uniBatchRealData.data());
    uint8_t *hostUniImag = reinterpret_cast<uint8_t *>(uniBatchImagData.data());
    uint8_t *hostOffset = reinterpret_cast<uint8_t *>(offsetData.data());

    CHECK_ACLRT(aclrtMemcpy(d_A, sizeA, hostA, sizeA, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACLRT(aclrtMemcpy(d_Ainv, sizeAinv, hostAinv, sizeAinv, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACLRT(aclrtMemcpy(d_info, sizeinfo, hostinfo, sizeinfo, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACLRT(aclrtMemcpy(d_UniReal, sizeUniReal, hostUniReal, sizeUniReal, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACLRT(aclrtMemcpy(d_UniImag, sizeUniImag, hostUniImag, sizeUniImag, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACLRT(aclrtMemcpy(d_Offset, sizeOffset, hostOffset, sizeOffset, ACL_MEMCPY_HOST_TO_DEVICE));

    // 计算Tiling数据并拷贝到Device
    CmatinvBatchedTilingData tiling = CalTilingData(numBlocks, DTYPE_COMPLEX64, n, batchSize);
    uint8_t *tilingDevice = nullptr;
    CHECK_ACLRT(aclrtMalloc((void **)&tilingDevice, sizeof(CmatinvBatchedTilingData), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACLRT(aclrtMemcpy(tilingDevice, sizeof(CmatinvBatchedTilingData),
                            &tiling, sizeof(CmatinvBatchedTilingData),
                            ACL_MEMCPY_HOST_TO_DEVICE));

    // 分配workSpace空间
    uint8_t *workSpace = nullptr;
    CHECK_ACLRT(aclrtMalloc((void **)&workSpace, WORKSPACE_SIZE, ACL_MEM_MALLOC_HUGE_FIRST));

    // 固定写法，调用kernel
    cmatinv_batched_kernel_do(d_A, d_UniReal, d_UniImag, d_Offset, d_Ainv, workSpace, tilingDevice, numBlocks, stream);
    aclrtSynchronizeStream(stream);

    // 拷贝结果回host
    CHECK_ACLRT(aclrtMemcpy(hostAinv, sizeAinv, d_Ainv, sizeAinv, ACL_MEMCPY_DEVICE_TO_HOST));

    // 释放设备内存
    aclrtFree(d_A);
    aclrtFree(d_UniReal);
    aclrtFree(d_UniImag);
    aclrtFree(d_Offset);
    aclrtFree(d_Ainv);
    aclrtFree(workSpace);
    aclrtFree(tilingDevice);

    return ACL_SUCCESS;
}
```

### Kernel侧开发
kernel侧负责实际的矩阵求逆计算。Kernel相关的`Compute`、`CopyIn`、`CopyOut`等概念，可访问[术语表-昇腾社区](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/900beta2/opdevg/Ascendcopdevg/atlas_ascendc_10_00013.html)查看。

### cmatinv_batched_kernel.cpp

文件路径：`src/cmatinv_batched/cmatinv_batched_kernel.cpp`
主要功能：核函数入口，解析Tiling数据并调用算子类; 定义CmatinvBatchedAIV模板类，实现矩阵求逆的核心算法。

#### 核函数入口

```c++
__global__ __aicore__ void
cmatinv_batched_kernel(GM_ADDR dA, GM_ADDR dUniReal, GM_ADDR dUniImag,
                       GM_ADDR dOffset, GM_ADDR dAinv, GM_ADDR workSpace,
                       GM_ADDR tilingGm) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    // 解析数据类型
    auto tilingBuf = reinterpret_cast<__gm__ uint8_t *>(tilingGm);
    uint32_t dtype = (*(__gm__ uint32_t *)((__gm__ uint8_t *)tilingBuf));

    // 根据数据类型选择不同的模板实例
    if (dtype > 0) {
        CmatinvBatched::CmatinvBatchedAIV<float> op;
        op.Init(dA, dUniReal, dUniImag, dOffset, dAinv, workSpace, tilingGm);
        op.Process();
    } else {
        CmatinvBatched::CmatinvBatchedAIV<half> op;
        op.Init(dA, dUniReal, dUniImag, dOffset, dAinv, workSpace, tilingGm);
        op.Process();
    }
}

// Kernel调用封装函数
void cmatinv_batched_kernel_do(GM_ADDR dA, GM_ADDR dUniReal, GM_ADDR dUniImag,
                               GM_ADDR dOffset, GM_ADDR dAinv,
                               GM_ADDR workSpace, GM_ADDR tilingGm,
                               uint32_t numBlocks, void *stream) {
    cmatinv_batched_kernel<<<numBlocks, nullptr, stream>>>(dA, dUniReal, dUniImag, dOffset, dAinv, workSpace, tilingGm);
}
```

#### 算子核函数实现

```c++
#include <cstdint>
#include "kernel_operator.h"

using namespace AscendC;

namespace CmatinvBatched {

constexpr uint32_t BYTENUM_BLOCK = 32;
constexpr uint32_t BYTENUM_REPEAT = 256;

constexpr uint32_t COMPLEX_ELENUM = 2;
constexpr uint32_t MAX_CORE_CNT = 40;

constexpr uint32_t ELENUM_BLOCK_FP32 = 8;
constexpr uint32_t ELENUM_REPEAT_FP32 = 64;
constexpr uint32_t ELENUM_BLOCK_FP16 = 16;
constexpr uint32_t ELENUM_REPEAT_FP16 = 128;

constexpr uint32_t BASE_SIZE_ONE_ITERATION = 64 * 1024; // 64 kb
constexpr uint32_t BASE_COMPLEX64_NUM = BASE_SIZE_ONE_ITERATION / sizeof(float) / COMPLEX_ELENUM; // 8192
constexpr uint32_t MAX_BATCH_NUM = 128;
constexpr uint32_t MAX_STRIDE_NUM = 255;
constexpr uint32_t MAX_REPEAT_NUM = 255;
constexpr uint32_t MAX_UBUF_SIZE = 192 * 1024; // 192kb

template <typename T>
class CmatinvBatchedAIV {
public:
    __aicore__ inline CmatinvBatchedAIV(){};
    __aicore__ inline void Init(GM_ADDR dA, GM_ADDR dUniReal, GM_ADDR dUniImag,
        GM_ADDR dOffset, GM_ADDR dAinv, GM_ADDR workSpace, GM_ADDR tilingGm);

    __aicore__ inline void InitUbuf();
    __aicore__ inline void InitTempUbuf(LocalTensor<float> ubufLocal, uint32_t allocOffset);
    __aicore__ inline void ParseTilingData(GM_ADDR tilingGm);

    __aicore__ inline void Process();
    __aicore__ inline void SingleProcess();

    __aicore__ inline void CopyCmatBatchGmToUb(LocalTensor<T> dst,
        GlobalTensor<T> src, uint32_t matColSize, uint32_t batchSize);
    __aicore__ inline void CopyUniMatBatchGmToUb(LocalTensor<float> dst, GlobalTensor<float> src,
        uint32_t matColSize, uint32_t batchSize, uint32_t isComplex);
    __aicore__ inline void CopyVecGmToUbUint32(LocalTensor<uint32_t> dst,
        GlobalTensor<uint32_t> src, uint32_t len);
    __aicore__ inline void CopyVecGmToUb(LocalTensor<float> dst,
        GlobalTensor<float> src, uint32_t len);
    __aicore__ inline void CopyVecUbToGm(GlobalTensor<T> dst,
        LocalTensor<T> src, uint32_t len);

    __aicore__ inline void ComputeComplexScalarOffset();
    __aicore__ inline void PrepareDataForHalf(uint32_t matColSize, uint32_t batchSize);
    __aicore__ inline void SeparateComplexMat();
    __aicore__ inline void CollectScalarSingle(LocalTensor<float> collectDst, uint32_t sOffset);
    __aicore__ inline void ComplexScalarDiv();

    __aicore__ inline void RealScalarVecBatchMul(LocalTensor<float> dst,
        LocalTensor<float> src0, LocalTensor<float> src1, uint32_t oneMatOffset);
    __aicore__ inline void RealScalarVecBatchSub(LocalTensor<float> dst,
        LocalTensor<float> src, uint32_t oneMatOffset);
    __aicore__ inline void RealVecScalarBatchDiv(LocalTensor<float> dst,
        LocalTensor<float> src0, LocalTensor<float> src1, uint32_t oneMatOffset);

    __aicore__ inline void ComplexScalarVecBatchMul(LocalTensor<float> matReal,
        LocalTensor<float> matImag, uint32_t oneMatOffset);
    __aicore__ inline void ComputeAndUpdateAj(LocalTensor<float> AjReal,
        LocalTensor<float> AjImag, uint32_t oneMatOffset);
    __aicore__ inline void ComplexVecScalarBatchDiv(LocalTensor<float> vecReal,
        LocalTensor<float> vecImag, uint32_t oneMatOffset);
    __aicore__ inline void ComplexCombinationAndCopyout(uint32_t outOffset, uint32_t batchSize);

private:
    static constexpr bool IS_FLOAT = IsSameType<T, float>::value;  // half or float

    TPipe pipe;

    GlobalTensor<T> inAGM;
    GlobalTensor<float> uniRealGM;
    GlobalTensor<float> uniImagGM;
    GlobalTensor<uint32_t> offsetGM;
    GlobalTensor<T> outGM;
    GlobalTensor<float> workGM;

    TBuf<QuePosition::VECCALC> uBuf;

    // main buf
    LocalTensor<float> invSepLocal;
    LocalTensor<float> invRealLocal;
    LocalTensor<float> invImagLocal;
    LocalTensor<float> matSepLocal;
    LocalTensor<float> matRealLocal;
    LocalTensor<float> matImagLocal;
    LocalTensor<float> matInLocal;

    // temp buf
    LocalTensor<float> preLocal;
    LocalTensor<float> preRealLocal;
    LocalTensor<float> preImagLocal;
    LocalTensor<float> afterLocal;
    LocalTensor<float> afterRealLocal;
    LocalTensor<float> afterImagLocal;
    LocalTensor<float> resLocal;
    LocalTensor<float> resRealLocal;
    LocalTensor<float> resImagLocal;

    LocalTensor<float> scalarTempLocal;
    LocalTensor<float> scalarBrcbLocal;
    LocalTensor<float> scalarBrcbRealLocal;
    LocalTensor<float> scalarBrcbImagLocal;
    LocalTensor<float> scalarBrcbAugLocal;

    LocalTensor<float> updateTempRealLocal;
    LocalTensor<float> updateTempImagLocal;
    LocalTensor<float> updateTempAugRealLocal;
    LocalTensor<float> updateTempAugImagLocal;

    LocalTensor<uint32_t> collectScalarOffsetLocal;
    LocalTensor<uint32_t> complexCombineOffsetLocal;

    uint32_t n = 0;
    uint32_t offset = 0;
    uint32_t calNum = 0;

    uint32_t alignedComplexMatSize = 0;
    uint32_t batchNumPerRepeat = 0;
    uint32_t oneMatUbOffsetFp32 = 0;

    int32_t coreIdx;
};

template <typename T>
__aicore__ inline void CmatinvBatchedAIV<T>::Init(
    GM_ADDR dA, GM_ADDR dUniReal, GM_ADDR dUniImag,
    GM_ADDR dOffset, GM_ADDR dAinv, GM_ADDR workSpace, GM_ADDR tilingGm)
{
    SetMaskNorm();
    SetAtomicNone();

    this->coreIdx = GetBlockIdx();

    ParseTilingData(tilingGm);

    this->inAGM.SetGlobalBuffer((__gm__ T *)dA);
    this->uniRealGM.SetGlobalBuffer((__gm__ float *)dUniReal);
    this->uniImagGM.SetGlobalBuffer((__gm__ float *)dUniImag);
    this->offsetGM.SetGlobalBuffer((__gm__ uint32_t *)dOffset);
    this->outGM.SetGlobalBuffer((__gm__ T *)dAinv);

    this->workGM.SetGlobalBuffer((__gm__ float *)workSpace);

    InitUbuf();
    PipeBarrier<PIPE_ALL>();
}

template <typename T>
__aicore__ inline void CmatinvBatchedAIV<T>::InitUbuf()
{
    /*
        can process 64kb one time,
        can be 8 * 32 * 32 ~ 128 * 8 * 8 ~ 512 * 2 * 8 (complex64 num)
        the batch size ranges [8, 512]
        the size of matrix ranges [2, 32]
    */
    this->alignedComplexMatSize = (this->n + ELENUM_BLOCK_FP32 - 1) / ELENUM_BLOCK_FP32 * ELENUM_BLOCK_FP32;

    this->batchNumPerRepeat = BASE_COMPLEX64_NUM / (this->n * this->alignedComplexMatSize); // [8, 512]
    if (this->batchNumPerRepeat > MAX_BATCH_NUM) {
        this->batchNumPerRepeat = MAX_BATCH_NUM;
    }
    this->batchNumPerRepeat = this->batchNumPerRepeat / ELENUM_BLOCK_FP32 * ELENUM_BLOCK_FP32;

    // offset of one matrix in ub, mat_size x matAlignedSize, 8 * 8 = 64
    this->oneMatUbOffsetFp32 = this->n * this->alignedComplexMatSize;

    this->pipe.InitBuffer(this->uBuf, MAX_UBUF_SIZE);
    LocalTensor<float> ubufLocal = uBuf.Get<float>();

    // init main buf
    uint32_t allocOffset = 0;
    this->invSepLocal = ubufLocal[allocOffset]; // 64kb
    this->invRealLocal = ubufLocal[allocOffset]; // 32kb
    allocOffset += BASE_COMPLEX64_NUM;
    this->invImagLocal = ubufLocal[allocOffset]; // 32kb
    allocOffset += BASE_COMPLEX64_NUM;
    this->matSepLocal = ubufLocal[allocOffset]; // 64kb
    this->matRealLocal = ubufLocal[allocOffset]; // 32kb
    allocOffset += BASE_COMPLEX64_NUM;
    this->matImagLocal = ubufLocal[allocOffset]; // 32kb
    allocOffset += BASE_COMPLEX64_NUM;
    this->matInLocal = ubufLocal[allocOffset]; // 64kb

    // reuse mat sep addr for saving complex combination offset
    this->complexCombineOffsetLocal = this->matSepLocal.template ReinterpretCast<uint32_t>();

    // init temp buf, reuse mat in buf
    InitTempUbuf(ubufLocal, allocOffset);
}

template <typename T>
__aicore__ inline void CmatinvBatchedAIV<T>::InitTempUbuf(LocalTensor<float> ubufLocal, uint32_t allocOffset)
{
    uint32_t alignedBatchSize = (this->batchNumPerRepeat +
        ELENUM_REPEAT_FP32 - 1) / ELENUM_REPEAT_FP32 * ELENUM_REPEAT_FP32; // 256 bytes

    this->collectScalarOffsetLocal = ubufLocal[allocOffset].template ReinterpretCast<uint32_t>();
    allocOffset += alignedBatchSize * COMPLEX_ELENUM; // 512 bytes
    this->preLocal = ubufLocal[allocOffset]; // 1kb ~ 4kb, 1kb
    this->preRealLocal = ubufLocal[allocOffset]; // num of alignedBatchSize scalar
    allocOffset += alignedBatchSize; // 256 bytes
    this->preImagLocal = ubufLocal[allocOffset]; // num of alignedBatchSize scalar
    allocOffset += alignedBatchSize; // 256 bytes

    this->afterLocal = ubufLocal[allocOffset]; // 1kb ~ 4kb, 1kb
    this->afterRealLocal = ubufLocal[allocOffset];
    allocOffset += alignedBatchSize; // 256 bytes
    this->afterImagLocal = ubufLocal[allocOffset];
    allocOffset += alignedBatchSize; // 256 bytes

    this->resLocal = ubufLocal[allocOffset]; // 1kb ~ 4kb, 1kb
    this->resRealLocal = ubufLocal[allocOffset];
    allocOffset += alignedBatchSize; // 256 bytes
    this->resImagLocal = ubufLocal[allocOffset];
    allocOffset += alignedBatchSize; // 256 bytes
    this->scalarTempLocal = ubufLocal[allocOffset]; // 512bytes ~ 2kb, 512 bytes
    allocOffset += alignedBatchSize; // 256 bytes

    uint32_t brcbEleNum = alignedBatchSize * ELENUM_BLOCK_FP32 * COMPLEX_ELENUM; // 64 * 32 * 2 = 4kb
    this->scalarBrcbLocal = ubufLocal[allocOffset]; // 4 ~ 32 kb, 4kb
    this->scalarBrcbRealLocal = ubufLocal[allocOffset]; // 4 ~ 32 kb, 4kb
    allocOffset += brcbEleNum; // 4kb
    this->scalarBrcbImagLocal = ubufLocal[allocOffset]; // 4 ~ 32 kb, 4kb
    allocOffset += brcbEleNum; // 4kb
    this->scalarBrcbAugLocal = ubufLocal[allocOffset]; // 4 ~ 32 kb, 4kb
    allocOffset += brcbEleNum; // 4kb

    uint32_t updateTempEleNum = this->alignedComplexMatSize * this->batchNumPerRepeat; // 8kb
    this->updateTempRealLocal = ubufLocal[allocOffset]; // 4kb
    allocOffset += updateTempEleNum; // 8kb
    this->updateTempImagLocal = ubufLocal[allocOffset]; // 4kb
    allocOffset += updateTempEleNum; // 8kb
    this->updateTempAugRealLocal = ubufLocal[allocOffset]; // 4kb
    this->updateTempAugImagLocal = ubufLocal[allocOffset]; // 4kb
}

template <typename T>
__aicore__ inline void CmatinvBatchedAIV<T>::ParseTilingData(GM_ADDR tilingGm)
{
    // skip dtype
    uint32_t locId = 1;
    auto tilingBuf = reinterpret_cast<__gm__ uint8_t *>(tilingGm);
    this->n = (*(__gm__ uint32_t *)((__gm__ uint8_t *)tilingBuf + locId * sizeof(uint32_t))); // num of complex elements
    locId++;
    this->offset = (*(
        __gm__ uint32_t *)((__gm__ uint8_t *)tilingBuf + locId * sizeof(uint32_t) + sizeof(uint32_t) * this->coreIdx));
    locId += MAX_CORE_CNT;
    this->calNum = (*(
        __gm__ uint32_t *)((__gm__ uint8_t *)tilingBuf + locId * sizeof(uint32_t) + sizeof(uint32_t) * this->coreIdx));
}


template <typename T>
__aicore__ inline void CmatinvBatchedAIV<T>::Process()
{
    auto eventId = EVENT_ID0;
    uint32_t overallRepeatTime = this->calNum / this->batchNumPerRepeat;
    uint32_t remainBatchNum = this->calNum % this->batchNumPerRepeat;
    if (remainBatchNum > 0) {
        overallRepeatTime++;
    }

    uint32_t batchOffset = this->batchNumPerRepeat * this->n * this->n * COMPLEX_ELENUM;
    uint32_t currentBatchSize = this->batchNumPerRepeat;
    uint32_t currOffset = this->offset;
    for (uint32_t i = 0; i < overallRepeatTime; i++) {
        SetFlag<HardEvent::MTE3_MTE2>(eventId);
        WaitFlag<HardEvent::MTE3_MTE2>(eventId);

        if (remainBatchNum > 0 && i == overallRepeatTime - 1) {
            currentBatchSize = remainBatchNum;
        }

        // copy A batch
        if constexpr (IS_FLOAT) {
            LocalTensor<T> inLocal = this->matInLocal.template ReinterpretCast<T>();
            CopyCmatBatchGmToUb(inLocal, this->inAGM[currOffset], this->n * COMPLEX_ELENUM, currentBatchSize);
        } else {
            LocalTensor<T> inLocal = this->matSepLocal.template ReinterpretCast<T>();
            CopyCmatBatchGmToUb(inLocal, this->inAGM[currOffset], this->n * COMPLEX_ELENUM, currentBatchSize);

            SetFlag<HardEvent::MTE2_V>(eventId);
            WaitFlag<HardEvent::MTE2_V>(eventId);

            PrepareDataForHalf(this->n * COMPLEX_ELENUM, currentBatchSize);
        }

        // uni real part, uni imag part
        CopyUniMatBatchGmToUb(this->invRealLocal, this->uniRealGM, this->alignedComplexMatSize, currentBatchSize, 0);
        CopyUniMatBatchGmToUb(this->invImagLocal, this->uniImagGM, this->alignedComplexMatSize, currentBatchSize, 0);

        SetFlag<HardEvent::MTE2_V>(eventId);
        WaitFlag<HardEvent::MTE2_V>(eventId);

        SingleProcess();

        SetFlag<HardEvent::V_MTE3>(eventId);
        WaitFlag<HardEvent::V_MTE3>(eventId);

        // copy out
        ComplexCombinationAndCopyout(currOffset, currentBatchSize);
        currOffset += batchOffset;
    }
    PipeBarrier<PIPE_ALL>();
}


template <typename T>
__aicore__ inline void CmatinvBatchedAIV<T>::SingleProcess()
{
    // complex separation
    SeparateComplexMat();
    PipeBarrier<PIPE_ALL>();

    ComputeComplexScalarOffset();
    PipeBarrier<PIPE_ALL>();
    for (uint16_t elementIdx = 0; elementIdx < this->n; elementIdx++) {
        // iterate diagonal elements
        // collect diagonal element, e.g., aii
        uint32_t preOffset = elementIdx * this->alignedComplexMatSize + elementIdx;
        CollectScalarSingle(this->preLocal, preOffset);

        uint32_t eleOffset = elementIdx * this->alignedComplexMatSize;
        LocalTensor<float> tmpAiReal = this->matRealLocal[eleOffset];
        LocalTensor<float> tmpAiImag = this->matImagLocal[eleOffset];
        LocalTensor<float> tmpAiInvReal = this->invRealLocal[eleOffset];
        LocalTensor<float> tmpAiInvImag = this->invImagLocal[eleOffset];

        for (uint16_t rowIdx = 0; rowIdx < this->n; rowIdx++) {
            // iterate elements in i-th column except aii
            if (rowIdx == elementIdx) {
                continue;
            }

            uint32_t rowOffset = rowIdx * this->alignedComplexMatSize;
            LocalTensor<float> tmpAjReal = this->matRealLocal[rowOffset];
            LocalTensor<float> tmpAjImag = this->matImagLocal[rowOffset];
            LocalTensor<float> tmpAjInvReal = this->invRealLocal[rowOffset];
            LocalTensor<float> tmpAjInvImag = this->invImagLocal[rowOffset];

            // suppose the collected element is aji
            uint32_t afterOffset = rowIdx * this->alignedComplexMatSize + elementIdx;
            CollectScalarSingle(this->afterLocal, afterOffset);
            PipeBarrier<PIPE_V>();

            ComplexScalarDiv();
            PipeBarrier<PIPE_V>();

            // compute and update A[j,:] = A[j,:] - (aji / aii) * A[i,:]
            // (aji / aii) * A[i,:]
            ComplexScalarVecBatchMul(tmpAiReal, tmpAiImag, this->oneMatUbOffsetFp32);
            PipeBarrier<PIPE_V>();

            ComputeAndUpdateAj(tmpAjReal, tmpAjImag, this->oneMatUbOffsetFp32);
            PipeBarrier<PIPE_V>();

            // update inv
            ComplexScalarVecBatchMul(tmpAiInvReal, tmpAiInvImag, this->oneMatUbOffsetFp32);
            PipeBarrier<PIPE_V>();

            ComputeAndUpdateAj(tmpAjInvReal, tmpAjInvImag, this->oneMatUbOffsetFp32);
            PipeBarrier<PIPE_V>();
        }

        // update A[i,:] = A[i,:] / aii
        ComplexVecScalarBatchDiv(tmpAiReal, tmpAiImag, this->oneMatUbOffsetFp32);
        PipeBarrier<PIPE_V>();

        ComplexVecScalarBatchDiv(tmpAiInvReal, tmpAiInvImag, this->oneMatUbOffsetFp32);
        PipeBarrier<PIPE_V>();
    }
}


template <typename T>
__aicore__ inline void CmatinvBatchedAIV<T>::CopyCmatBatchGmToUb(LocalTensor<T> dst,
    GlobalTensor<T> src, uint32_t matColSize, uint32_t batchSize)
{
    uint32_t matRowSize = this->n;
    uint16_t blockCnt = matRowSize * batchSize;
    uint32_t blockLen = matColSize * sizeof(T);
    uint32_t srcStride = 0;
    uint32_t dstStride = 0;
    if constexpr (IS_FLOAT) {
        uint32_t paddingBlockNum = (blockLen + BYTENUM_BLOCK - 1) / BYTENUM_BLOCK;
        if (paddingBlockNum % COMPLEX_ELENUM != 0) {
            dstStride = 1;
        }
    }

    DataCopyExtParams copyParams{blockCnt, blockLen, srcStride, dstStride, 0};
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    DataCopyPad(dst, src, copyParams, padParams);
}


template <typename T>
__aicore__ inline void CmatinvBatchedAIV<T>::CopyUniMatBatchGmToUb(LocalTensor<float> dst, GlobalTensor<float> src,
    uint32_t matColSize, uint32_t batchSize, uint32_t isComplex)
{
    /*
        GM matrix shape:
            | a11, a12, ..., a1n|
            | a21, a22, ..., a2n|
            | ..., ..., ..., ...|
            | an1, ..., ..., ann|
        UB matrix shape:
            | a11, a12, ..., a1n, 0, 0, ..., 0| // padding
            | a21, a22, ..., a2n, 0, 0, ..., 0|
            | ..., ..., ..., ..., 0, 0, ..., 0|
            | an1, ..., ..., ann, 0, 0, ..., 0|
    */
    // copy matrix row by row

    uint32_t matRowSize = this->n;
    uint16_t blockCnt = matRowSize * batchSize;
    uint32_t blockLen = matColSize * sizeof(float);
    uint32_t srcStride = 0;
    uint32_t dstStride = 0;
    uint32_t paddingBlockNum = (matColSize + ELENUM_BLOCK_FP32 - 1) / ELENUM_BLOCK_FP32;
    if (isComplex && (paddingBlockNum % COMPLEX_ELENUM != 0)) {
        dstStride = 1;
    }

    DataCopyExtParams copyParams{blockCnt, blockLen, srcStride, dstStride, 0};
    DataCopyPadExtParams<float> padParams{false, 0, 0, 0};
    DataCopyPad(dst, src, copyParams, padParams);
}


template <typename T>
__aicore__ inline void CmatinvBatchedAIV<T>::CopyVecGmToUbUint32(LocalTensor<uint32_t> dst,
    GlobalTensor<uint32_t> src, uint32_t len)
{
    uint16_t blockCnt = 1;
    uint32_t blockLen = len * sizeof(uint32_t);

    DataCopyExtParams copyParams{blockCnt, blockLen, 0, 0, 0};
    DataCopyPadExtParams<uint32_t> padParams{false, 0, 0, 0};
    DataCopyPad(dst, src, copyParams, padParams);
}


template <typename T>
__aicore__ inline void CmatinvBatchedAIV<T>::CopyVecGmToUb(LocalTensor<float> dst,
    GlobalTensor<float> src, uint32_t len)
{
    uint16_t blockCnt = 1;
    uint32_t blockLen = len * sizeof(float);

    DataCopyExtParams copyParams{blockCnt, blockLen, 0, 0, 0};
    DataCopyPadExtParams<float> padParams{false, 0, 0, 0};
    DataCopyPad(dst, src, copyParams, padParams);
}


template <typename T>
__aicore__ inline void CmatinvBatchedAIV<T>::CopyVecUbToGm(GlobalTensor<T> dst,
    LocalTensor<T> src, uint32_t len) {
    uint16_t blockCnt = 1;
    uint32_t blockLen = len * sizeof(T);

    DataCopyExtParams copyParams{blockCnt, blockLen, 0, 0, 0};
    DataCopyPad(dst, src, copyParams);
}


template <typename T>
__aicore__ inline void CmatinvBatchedAIV<T>::ComputeComplexScalarOffset()
{
    LocalTensor<uint32_t> offsetLocal = this->collectScalarOffsetLocal;
    uint32_t oneMatOffset = this->oneMatUbOffsetFp32; // offset of one matrix in ub, matSize x matAlignedSize
    uint32_t batchSize = this->batchNumPerRepeat;
    uint32_t imagOffset = BASE_SIZE_ONE_ITERATION / COMPLEX_ELENUM; // 32kb

    uint32_t alignedBatchSize = (batchSize + ELENUM_REPEAT_FP32 - 1)
        / ELENUM_REPEAT_FP32 * ELENUM_REPEAT_FP32; // 128

    // scalar real part
    for (uint32_t j = 0; j < alignedBatchSize; j++) {
        uint32_t offsetVal = 0;
        if (j < batchSize) {
            offsetVal = oneMatOffset * j * sizeof(float); // real part
        } else {
            offsetVal = 0; // useless num, set to 0
        }
        offsetLocal.SetValue(j, offsetVal);
    }
    // scalar imag part
    for (uint32_t i = 0; i < alignedBatchSize; i++) {
        uint32_t offsetVal = 0;
        if (i < batchSize) {
            offsetVal = sizeof(float) * (i * oneMatOffset) + imagOffset; // imag part
        } else {
            offsetVal = 0; // useless num, set to 0
        }
        offsetLocal.SetValue(alignedBatchSize + i, offsetVal);
    }
}


template <typename T>
__aicore__ inline void CmatinvBatchedAIV<T>::PrepareDataForHalf(uint32_t matColSize, uint32_t batchSize)
{
    LocalTensor<half> src = this->matSepLocal.template ReinterpretCast<half>();
    LocalTensor<float> dst = this->matInLocal;

    uint32_t matRowSize = this->n;
    uint32_t blockCnt = matRowSize * batchSize;
    uint32_t blockLen = matColSize * sizeof(half);
    uint32_t paddingBlockNum = (blockLen + BYTENUM_BLOCK - 1) / BYTENUM_BLOCK;
    uint32_t vecCastRepeatNum = (blockCnt * paddingBlockNum * BYTENUM_BLOCK - 1) / BYTENUM_REPEAT + 1;

    Cast(dst, src, RoundMode::CAST_NONE, vecCastRepeatNum * ELENUM_REPEAT_FP16);
    PipeBarrier<PIPE_V>();
}


template <typename T>
__aicore__ inline void CmatinvBatchedAIV<T>::SeparateComplexMat()
{
    LocalTensor<float> matInner = this->matInLocal;
    LocalTensor<float> realInner = this->matRealLocal;
    LocalTensor<float> imagInner = this->matImagLocal;
    uint32_t matSize = this->n;
    uint32_t batchSize = this->batchNumPerRepeat;

    uint32_t alignedFpMatSize = (matSize * COMPLEX_ELENUM + ELENUM_BLOCK_FP32 - 1)
        / ELENUM_BLOCK_FP32 * ELENUM_BLOCK_FP32;
    uint32_t dstGap = 0;
    uint32_t paddingBlockNum = (matSize * COMPLEX_ELENUM + ELENUM_BLOCK_FP32 - 1)
        / ELENUM_BLOCK_FP32 * ELENUM_BLOCK_FP32;
    if ((paddingBlockNum / ELENUM_BLOCK_FP32) % COMPLEX_ELENUM != 0) {
        dstGap = 1;
    }

    uint32_t matAlignedSize = alignedFpMatSize + ELENUM_BLOCK_FP32 * dstGap;
    uint16_t repeatTime = (matSize * batchSize * matAlignedSize +
        ELENUM_REPEAT_FP32 - 1) / ELENUM_REPEAT_FP32;

    uint64_t rsvdCnt = 0;
    GatherMask(realInner, matInner, 1, false, 0, {1, repeatTime, 8, 8}, rsvdCnt);
    GatherMask(imagInner, matInner, 2, false, 0, {1, repeatTime, 8, 8}, rsvdCnt);
}


template <typename T>
__aicore__ inline void CmatinvBatchedAIV<T>::CollectScalarSingle(LocalTensor<float> collectDst,
    uint32_t sOffset)
{
    /*
        collect scalar from each matrix
    */
    LocalTensor<float> matInner = this->matSepLocal;
    LocalTensor<uint32_t> offsetInner = this->collectScalarOffsetLocal;
    uint32_t batchSize = this->batchNumPerRepeat;

    uint8_t repeatTime = (batchSize + ELENUM_REPEAT_FP32 - 1) /
        ELENUM_REPEAT_FP32 * COMPLEX_ELENUM;
    int32_t calCount = repeatTime * ELENUM_REPEAT_FP32;

    Gather(collectDst, matInner, offsetInner, sOffset * sizeof(float), calCount);
}


template <typename T>
__aicore__ inline void CmatinvBatchedAIV<T>::ComplexScalarDiv()
{
    /*
        given (a + bi) / (c + di)
        result real part: (ac + bd) / (c^2 + d^2)
        result imag part: (bc - ad) / (c^2 + d^2)
    */
    uint32_t len = this->batchNumPerRepeat;
    uint32_t repeatTime = (len + ELENUM_REPEAT_FP32 - 1) / ELENUM_REPEAT_FP32;

    // compute c^2 + d^2
    Mul(this->scalarTempLocal, this->preRealLocal, this->preRealLocal,
        ELENUM_REPEAT_FP32, repeatTime, {1, 1, 1, 8, 8, 8});
    Mul(this->resRealLocal, this->preImagLocal, this->preImagLocal,
        ELENUM_REPEAT_FP32, repeatTime, {1, 1, 1, 8, 8, 8});
    PipeBarrier<PIPE_V>();
    Add(this->scalarTempLocal, this->scalarTempLocal, this->resRealLocal,
        ELENUM_REPEAT_FP32, repeatTime, {1, 1, 1, 8, 8, 8}); // c^2 + d^2
    PipeBarrier<PIPE_V>();

    // compute ac, ad, bd
    Mul(this->resRealLocal, this->afterRealLocal, this->preRealLocal,
        ELENUM_REPEAT_FP32, repeatTime, {1, 1, 1, 8, 8, 8}); // ac
    PipeBarrier<PIPE_V>();
    Mul(this->afterRealLocal, this->afterRealLocal, this->preImagLocal,
        ELENUM_REPEAT_FP32, repeatTime, {1, 1, 1, 8, 8, 8}); // ad
    PipeBarrier<PIPE_V>();
    Mul(this->resImagLocal, this->afterImagLocal, this->preImagLocal,
        ELENUM_REPEAT_FP32, repeatTime, {1, 1, 1, 8, 8, 8}); // bd
    PipeBarrier<PIPE_V>();

    // compute ac + bd
    Add(this->resRealLocal, this->resRealLocal, this->resImagLocal,
        ELENUM_REPEAT_FP32, repeatTime, {1, 1, 1, 8, 8, 8});
    PipeBarrier<PIPE_V>();

    // compute (ac + bd) / (c^2 + d^2)
    Div(this->resRealLocal, this->resRealLocal, this->scalarTempLocal,
        ELENUM_REPEAT_FP32, repeatTime, {1, 1, 1, 8, 8, 8});
    PipeBarrier<PIPE_V>();

    // compute bc
    Mul(this->resImagLocal, this->afterImagLocal, this->preRealLocal,
        ELENUM_REPEAT_FP32, repeatTime, {1, 1, 1, 8, 8, 8}); // bc
    PipeBarrier<PIPE_V>();
    // compute bc - ad
    Sub(this->resImagLocal, this->resImagLocal, this->afterRealLocal,
        ELENUM_REPEAT_FP32, repeatTime, {1, 1, 1, 8, 8, 8});
    PipeBarrier<PIPE_V>();
    // compute (bc - ad) / (c^2 + d^2)
    Div(this->resImagLocal, this->resImagLocal, this->scalarTempLocal,
        ELENUM_REPEAT_FP32, repeatTime, {1, 1, 1, 8, 8, 8});
}


template <typename T>
__aicore__ inline void CmatinvBatchedAIV<T>::RealScalarVecBatchMul(LocalTensor<float> dst,
    LocalTensor<float> src0, LocalTensor<float> src1, uint32_t oneMatOffset)
{
    uint32_t matAlignedSize = this->alignedComplexMatSize;
    uint32_t batchSize = this->batchNumPerRepeat; // 64 aligned, 32
    uint8_t oneRowBlockStride = matAlignedSize / ELENUM_BLOCK_FP32;
    uint8_t oneMatBlockStride = oneMatOffset / ELENUM_BLOCK_FP32;
    uintptr_t oneMatBlockStrideFlag = oneMatOffset / ELENUM_BLOCK_FP32;
    uint32_t singleInstrRepeatTime = (matAlignedSize + ELENUM_BLOCK_FP32 - 1) / ELENUM_BLOCK_FP32;

    if (oneMatBlockStrideFlag * ELENUM_BLOCK_FP32 > MAX_STRIDE_NUM) {
        for (uint32_t j = 0; j < batchSize / ELENUM_BLOCK_FP32; j++) {
            Mul(dst[ELENUM_BLOCK_FP32 * matAlignedSize * j], src0[ELENUM_BLOCK_FP32 * oneMatOffset * j],
                src1[ELENUM_REPEAT_FP32 * j], ELENUM_REPEAT_FP32, (uint8_t)(singleInstrRepeatTime),
                {oneRowBlockStride, oneMatBlockStride, 1, 1, 1, 0});
        }
    } else {
        for (uint32_t i = 0; i < singleInstrRepeatTime; i++) {
            Mul(dst[ELENUM_BLOCK_FP32 * i], src0[ELENUM_BLOCK_FP32 * i],
                src1, ELENUM_REPEAT_FP32, (uint8_t)(batchSize / ELENUM_BLOCK_FP32),
                {oneRowBlockStride, oneMatBlockStride, 1,
                static_cast<uint8_t>(ELENUM_BLOCK_FP32 * oneRowBlockStride),
                static_cast<uint8_t>(ELENUM_BLOCK_FP32 * oneMatBlockStride), 8}); // vec.R x scalar.R
        }
    }
    PipeBarrier<PIPE_V>();
}


template <typename T>
__aicore__ inline void CmatinvBatchedAIV<T>::ComplexScalarVecBatchMul(LocalTensor<float> matReal,
    LocalTensor<float> matImag, uint32_t oneMatOffset)
{
    LocalTensor<float> scalarRealInner = this->resRealLocal;
    LocalTensor<float> scalarImagInner = this->resImagLocal;
    LocalTensor<float> scalarRealBrcbInner = this->scalarBrcbRealLocal;
    LocalTensor<float> scalarImagBrcbInner = this->scalarBrcbImagLocal;
    LocalTensor<float> resRealInner = this->updateTempRealLocal;
    LocalTensor<float> resImagInner = this->updateTempImagLocal;
    LocalTensor<float> resTempRealInner = this->updateTempAugRealLocal;
    LocalTensor<float> resTempImagInner = this->updateTempAugImagLocal;

    uint32_t matAlignedSize = this->alignedComplexMatSize;
    uint32_t batchSize = this->batchNumPerRepeat; // 64 aligned, 32
    /*
        given complex scalar and vec, compute scalar x vec
    */
    // ub_scalar_brcb stores: | R1, R1, ..., R1 | R2, .., R2 | ... | I1, ..., I1 | ... In |
    // real part: 64 * 8 nums, imag part 64 * 8 nums

    uint8_t brcbRepeatTime = (batchSize + ELENUM_BLOCK_FP32 - 1) / ELENUM_BLOCK_FP32; // 4
    Brcb(scalarRealBrcbInner, scalarRealInner, brcbRepeatTime, {1, 8});
    Brcb(scalarImagBrcbInner, scalarImagInner, brcbRepeatTime, {1, 8});
    PipeBarrier<PIPE_V>();

    /*
        need level-0 api to compute
            real part: vec.R x scalar.R - vec.I x scalar.I
            imag part: vec.I x scalar.R + vec.R x scalar.I
    */
    uint32_t resComputeRepeat = (matAlignedSize * batchSize + ELENUM_REPEAT_FP32 - 1) / ELENUM_REPEAT_FP32; // 2

    // vec.R x scalar.R
    RealScalarVecBatchMul(resRealInner, matReal, scalarRealBrcbInner, oneMatOffset);
    // vec.I x scalar.I
    RealScalarVecBatchMul(resTempRealInner, matImag, scalarImagBrcbInner, oneMatOffset);

    // vec.R x scalar.R - vec.I x scalar.I
    Sub(resRealInner, resRealInner, resTempRealInner, ELENUM_REPEAT_FP32, resComputeRepeat, {1, 1, 1, 8, 8, 8});
    PipeBarrier<PIPE_V>();

    // vec.I x scalar.R
    RealScalarVecBatchMul(resImagInner, matImag, scalarRealBrcbInner, oneMatOffset);
    // vec.I x scalar.R
    RealScalarVecBatchMul(resTempRealInner, matReal, scalarImagBrcbInner, oneMatOffset);

    // vec.I x scalar.R + vec.R x scalar.I
    Add(resImagInner, resImagInner, resTempRealInner, ELENUM_REPEAT_FP32, resComputeRepeat, {1, 1, 1, 8, 8, 8});
}


// dst = dst - src
template <typename T>
__aicore__ inline void CmatinvBatchedAIV<T>::RealScalarVecBatchSub(LocalTensor<float> dst,
    LocalTensor<float> src, uint32_t oneMatOffset)
{
    uint32_t matAlignedSize = this->alignedComplexMatSize;
    uint32_t batchSize = this->batchNumPerRepeat;
    uint8_t oneRowBlockStride = matAlignedSize / ELENUM_BLOCK_FP32; // 8
    uintptr_t oneMatBlockStrideFlag = oneMatOffset / ELENUM_BLOCK_FP32;
    uint8_t oneMatBlockStride = oneMatOffset / ELENUM_BLOCK_FP32; // 64 / 8 = 8, 256 / 8 = 64
    uint32_t singleInstrRepeatTime = (matAlignedSize + ELENUM_BLOCK_FP32 - 1) / ELENUM_BLOCK_FP32;

    if (oneMatBlockStrideFlag * ELENUM_BLOCK_FP32 > MAX_STRIDE_NUM) {
        for (uint32_t j = 0; j < batchSize / ELENUM_BLOCK_FP32; j++) {
            Sub(dst[ELENUM_BLOCK_FP32 * oneMatOffset * j], dst[ELENUM_BLOCK_FP32 * oneMatOffset * j],
                src[ELENUM_BLOCK_FP32 * matAlignedSize * j], ELENUM_REPEAT_FP32, (uint8_t)(singleInstrRepeatTime),
                {oneMatBlockStride, oneMatBlockStride, oneRowBlockStride, 1, 1, 1});
        }
    } else {
        for (uint32_t i = 0; i < singleInstrRepeatTime; i++) {
            Sub(dst[ELENUM_BLOCK_FP32 * i], dst[ELENUM_BLOCK_FP32 * i],
                src[ELENUM_BLOCK_FP32 * i], ELENUM_REPEAT_FP32, (uint8_t)(batchSize / ELENUM_BLOCK_FP32),
                {oneMatBlockStride, oneMatBlockStride, oneRowBlockStride,
                static_cast<uint8_t>(oneMatBlockStride * ELENUM_BLOCK_FP32),
                static_cast<uint8_t>(oneMatBlockStride * ELENUM_BLOCK_FP32),
                static_cast<uint8_t>(oneRowBlockStride * ELENUM_BLOCK_FP32)});
        }
    }
    PipeBarrier<PIPE_V>();
}


template <typename T>
__aicore__ inline void CmatinvBatchedAIV<T>::ComputeAndUpdateAj(LocalTensor<float> AjReal,
    LocalTensor<float> AjImag, uint32_t oneMatOffset)
{
    /*
        compute and update A[j,:] = A[j,:] - scalar * A[i,:]
    */
    LocalTensor<float> tempRealInner = this->updateTempRealLocal; // size: matAlignedSize * batchSize
    LocalTensor<float> tempImagInner = this->updateTempImagLocal; // size: matAlignedSize * batchSize

    // compute and update A[j,:] real part
    RealScalarVecBatchSub(AjReal, tempRealInner, oneMatOffset);

    // compute and update A[j,:] imag part
    RealScalarVecBatchSub(AjImag, tempImagInner, oneMatOffset);
}


template <typename T>
__aicore__ inline void CmatinvBatchedAIV<T>::RealVecScalarBatchDiv(LocalTensor<float> dst,
    LocalTensor<float> src0, LocalTensor<float> src1, uint32_t oneMatOffset)
{
    uint32_t matAlignedSize = this->alignedComplexMatSize;
    uint32_t batchSize = this->batchNumPerRepeat; // 64 aligned, 32
    uint8_t oneRowBlockStride = matAlignedSize / ELENUM_BLOCK_FP32;
    uint8_t oneMatBlockStride = oneMatOffset / ELENUM_BLOCK_FP32;
    uintptr_t oneMatBlockStrideFlag = oneMatOffset / ELENUM_BLOCK_FP32;
    uint32_t singleInstrRepeatTime = (matAlignedSize + ELENUM_BLOCK_FP32 - 1) / ELENUM_BLOCK_FP32;

    if (oneMatBlockStrideFlag * ELENUM_BLOCK_FP32 > MAX_STRIDE_NUM) {
        for (uint32_t j = 0; j < batchSize / ELENUM_BLOCK_FP32; j++) {
            Div(dst[ELENUM_BLOCK_FP32 * oneMatOffset * j], src0[ELENUM_BLOCK_FP32 * matAlignedSize * j],
                src1[ELENUM_REPEAT_FP32 * j], ELENUM_REPEAT_FP32, (uint8_t)(singleInstrRepeatTime),
                {oneMatBlockStride, oneRowBlockStride, 1, 1, 1, 0});
        }
    } else {
        for (uint32_t i = 0; i < singleInstrRepeatTime; i++) {
            Div(dst[ELENUM_BLOCK_FP32 * i], src0[ELENUM_BLOCK_FP32 * i],
                src1, ELENUM_REPEAT_FP32, (uint8_t)(batchSize / ELENUM_BLOCK_FP32),
                {oneMatBlockStride, oneRowBlockStride, 1, static_cast<uint8_t>(ELENUM_BLOCK_FP32 * oneMatBlockStride),
                static_cast<uint8_t>(ELENUM_BLOCK_FP32 * oneRowBlockStride), 8}); // vec.R / scalar.R
        }
    }
    PipeBarrier<PIPE_V>();
}


template <typename T>
__aicore__ inline void CmatinvBatchedAIV<T>::ComplexVecScalarBatchDiv(LocalTensor<float> vecReal,
    LocalTensor<float> vecImag, uint32_t oneMatOffset)
{
    /*
        update A[i,:] = A[i,:] / aii
        given (vec.R + vec.I) / (scalar.R + scalar.I)
        result real part: (vec.R * scalar.R + vec.I * scalar.I) / (scalar.R^2 + scalar.I^2)
        result imag part: (vec.I * scalar.R - vec.R * scalar.I) / (scalar.R^2 + scalar.I^2)
    */
    LocalTensor<float> scalarRealInner = this->preRealLocal; // should be ub_scalar + 0, read only
    LocalTensor<float> scalarImagInner = this->preImagLocal; // should be ub_scalar + 64, read only
    LocalTensor<float> scalarTempRealInner = this->afterRealLocal;
    LocalTensor<float> scalarTempImagInner = this->afterImagLocal;
    LocalTensor<float> scalarRealBrcbInner = this->scalarBrcbRealLocal;
    LocalTensor<float> scalarImagBrcbInner = this->scalarBrcbImagLocal;
    LocalTensor<float> scalarTempBrcbInner = this->scalarBrcbAugLocal;
    LocalTensor<float> tempRealInner = this->updateTempRealLocal; // size: matAlignedSize * batchSize
    LocalTensor<float> tempImagInner = this->updateTempImagLocal; // size: matAlignedSize * batchSize
    uint32_t matAlignedSize = this->alignedComplexMatSize;
    uint32_t batchSize = this->batchNumPerRepeat;
    uint32_t squareSumRepeat = (batchSize + ELENUM_REPEAT_FP32 - 1) / ELENUM_REPEAT_FP32;
    uint32_t resComputeRepeat = (matAlignedSize * batchSize + ELENUM_REPEAT_FP32 - 1) / ELENUM_REPEAT_FP32;
    uint8_t brcbRepeatTime = (batchSize + ELENUM_BLOCK_FP32 - 1) / ELENUM_BLOCK_FP32;

    // compute scalar.R^2 + scalar.I^2
    // scalar.R^2
    Mul(scalarTempRealInner, scalarRealInner, scalarRealInner,
        ELENUM_REPEAT_FP32, squareSumRepeat, {1, 1, 1, 8, 8, 8});
    // scalar.I^2
    Mul(scalarTempImagInner, scalarImagInner, scalarImagInner,
        ELENUM_REPEAT_FP32, squareSumRepeat, {1, 1, 1, 8, 8, 8});
    PipeBarrier<PIPE_V>();
    // scalar.R^2 + scalar.I^2
    Add(scalarTempRealInner, scalarTempRealInner, scalarTempImagInner,
        ELENUM_REPEAT_FP32, squareSumRepeat, {1, 1, 1, 8, 8, 8});
    // broadcast scalar.R
    Brcb(scalarRealBrcbInner, scalarRealInner, brcbRepeatTime, {1, 8});
    // broadcast scalar.I
    Brcb(scalarImagBrcbInner, scalarImagInner, brcbRepeatTime, {1, 8});
    PipeBarrier<PIPE_V>();
    // broadcast scalar.R^2 + scalar.I^2
    Brcb(scalarTempBrcbInner, scalarTempRealInner, brcbRepeatTime, {1, 8});

    // compute vec.R * scalar.R
    RealScalarVecBatchMul(tempRealInner, vecReal, scalarRealBrcbInner, oneMatOffset);
    // compute vec.I * scalar.I
    RealScalarVecBatchMul(tempImagInner, vecImag, scalarImagBrcbInner, oneMatOffset);
    // compute vec.R * scalar.R + vec.I * scalar.I
    Add(tempRealInner, tempRealInner, tempImagInner, ELENUM_REPEAT_FP32, resComputeRepeat, {1, 1, 1, 8, 8, 8});
    PipeBarrier<PIPE_V>();
    // compute vec.R * scalar.I
    RealScalarVecBatchMul(tempImagInner, vecReal, scalarImagBrcbInner, oneMatOffset);
    // (vec.R * scalar.R + vec.I * scalar.I) / (scalar.R^2 + scalar.I^2)
    RealVecScalarBatchDiv(vecReal, tempRealInner, scalarTempBrcbInner, oneMatOffset);
    // vec.I * scalar.R
    RealScalarVecBatchMul(tempRealInner, vecImag, scalarRealBrcbInner, oneMatOffset);
    // vec.I * scalar.R - vec.R * scalar.I
    Sub(tempRealInner, tempRealInner, tempImagInner, ELENUM_REPEAT_FP32, resComputeRepeat, {1, 1, 1, 8, 8, 8});
    PipeBarrier<PIPE_V>();
    // (vec.I * scalar.R - vec.R * scalar.I) / (scalar.R^2 + scalar.I^2)
    RealVecScalarBatchDiv(vecImag, tempRealInner, scalarTempBrcbInner, oneMatOffset);
}


template <typename T>
__aicore__ inline void CmatinvBatchedAIV<T>::ComplexCombinationAndCopyout(uint32_t outOffset, uint32_t batchSize)
{
    GlobalTensor<uint32_t> gmOffsetInner = this->offsetGM;
    GlobalTensor<T> gmMatOutInner = this->outGM[outOffset];
    LocalTensor<float> matInInner = this->invSepLocal;
    LocalTensor<uint32_t> offsetInner = this->complexCombineOffsetLocal;
    LocalTensor<float> matOutInner = this->matInLocal;

    uint32_t matRowSize = this->n; // complex
    uint32_t matColSize = this->n; // complex
    uint32_t matColFpAlignedSize = this->alignedComplexMatSize; // fp32, single mat, 8
    auto eventId = EVENT_ID0;

    uint32_t repeatTime = (matRowSize * matColFpAlignedSize * batchSize * COMPLEX_ELENUM +
        ELENUM_REPEAT_FP32 - 1) / ELENUM_REPEAT_FP32;

    PipeBarrier<PIPE_ALL>();

    // copy offset in
    uint32_t copyinSize = matRowSize * matColFpAlignedSize * batchSize * COMPLEX_ELENUM;
    copyinSize = (copyinSize + ELENUM_REPEAT_FP32 - 1) / ELENUM_REPEAT_FP32 * ELENUM_REPEAT_FP32;
    CopyVecGmToUbUint32(offsetInner, gmOffsetInner, copyinSize);

    SetFlag<HardEvent::MTE2_V>(eventId);
    WaitFlag<HardEvent::MTE2_V>(eventId);

    uint32_t cmdRepeats = repeatTime / MAX_REPEAT_NUM; // 255 repeats per time
    uint32_t remainRepeats = repeatTime % MAX_REPEAT_NUM;
    uint32_t currOffset = 0;
    for (uint32_t i = 0; i < cmdRepeats; i++) {
        Gather(matOutInner[currOffset], matInInner, offsetInner[currOffset], 0, MAX_REPEAT_NUM * ELENUM_REPEAT_FP32);
        currOffset += MAX_REPEAT_NUM * ELENUM_REPEAT_FP32;
        PipeBarrier<PIPE_ALL>();
    }
    if (remainRepeats > 0) {
        Gather(matOutInner[currOffset], matInInner, offsetInner[currOffset], 0, remainRepeats * ELENUM_REPEAT_FP32);
        PipeBarrier<PIPE_ALL>(); // necessary
    }

    if constexpr (IS_FLOAT) {
        LocalTensor<T> outLocal = matOutInner.template ReinterpretCast<T>();
        CopyVecUbToGm(gmMatOutInner, outLocal, matRowSize * matColSize * COMPLEX_ELENUM * batchSize);
    } else {
        LocalTensor<half> castDstLocal = matInInner.template ReinterpretCast<half>();
        uint32_t castRepeatNum = (matRowSize * matColSize * COMPLEX_ELENUM * batchSize - 1) / ELENUM_REPEAT_FP32 + 1;

        Cast(castDstLocal, matOutInner, RoundMode::CAST_NONE, castRepeatNum * ELENUM_REPEAT_FP32);

        SetFlag<HardEvent::V_MTE3>(eventId);
        WaitFlag<HardEvent::V_MTE3>(eventId);

        LocalTensor<T> outLocal = matInInner.template ReinterpretCast<T>();
        CopyVecUbToGm(gmMatOutInner, outLocal, matRowSize * matColSize * COMPLEX_ELENUM * batchSize);
    }
}
}  // namespace CmatinvBatched
```

## 算子测试用例补充

算子实现后，在`test`目录下新增目录`cmatinv_batched`，补充算子测试用例，测试算子的正确性。

### st/cases.json
文件路径：`tests/cmatinv_batched/st/cases.json`
主要功能：声明冒烟用例（矩阵形状、输入输出文件与精度判据），供公共 runner `tests/common/solver_smoke/runner.py` 消费。

求逆族没有逐元素可对照的 CPU 金标准（设备按自己的 LU 分解结果求逆，与 NumPy 的
分块路径不同，直接逐元素比较会把合法的舍入差判为失败），因此声明后向判据
`inverse_residual`：runner 用 `st/golden.py` 生成的原始输入乘以设备逆输出，与单位阵
逐元素比较（加宽累加后回落存储 dtype，保留溢出判负；整块全零的逆输出直接判失败）。

```json
{
  "profile": "cli",
  "deadline": 200,
  "argv": [
    "{device}",
    "{n}",
    "{batchSize}"
  ],
  "cases": [
    {
      "name": "cmatinv_batched_3_2",
      "description": "Two 3x3 complex inverses via CmatinvBatched, legacy default sizes",
      "n": 3,
      "batchSize": 2,
      "inputs": {
        "A": {
          "file": "A_gm.bin",
          "dtype": "complex64",
          "shape": ["batchSize", "n", "n"]
        }
      },
      "outputs": {
        "Ainv": {
          "file": "Ainv_gm.bin",
          "dtype": "complex64",
          "shape": ["batchSize", "n", "n"],
          "input": "A",
          "accuracy": {
            "strategy": "inverse_residual"
          }
        }
      }
    }
  ],
  "requires_arch": [
    "arch35"
  ],
  "accuracy": {
    "strategy": "inverse_residual"
  }
}
```

- `profile: cli` 表示「生成数据 → 带参执行测试二进制 → 读取输出比对」的通用流程；`argv` 中的 `{device}`、`{n}`、`{batchSize}` 由每个用例的标量字段渲染（`{device}` 缺省取 `$DEVICE_ID`/`$NPU_DEVICE_ID` 或 0）。
- `accuracy` 可在套件级声明并被用例级覆盖；`inverse_residual` 的缺省阈值 `rtol=atol=5e-3`、`mismatch_rate=1e-4` 钉在 `tests/common/solver_smoke/cases.py`，与存量 `verify_utils` 口径一致，可按用例覆写。
- `requires_arch: ["arch35"]` 与 CMake 的 SoC 门控对齐：runner 在不匹配的 SoC 上报 skip 而非失败。

### st/golden.py
文件路径：`tests/cmatinv_batched/st/golden.py`
主要功能：CPU 侧构造输入数据（本算子的判据是后向自校验，无需金标准输出）。

```python
import numpy as np

STORAGE_DTYPE = "complex64"
# 旧 gen_data.py 的固定种子：设备侧行为对齐的前提，勿随意改动。
LEGACY_SEED = 42


def gen_inputs(case, rng):
    """Reproduce the legacy batched diagonally-dominant complex matrices byte for byte.

    ``rng`` 由框架按用例 seed 构造；历史数据固定使用 seed 42，故忽略入参，与
    cgetri_batched 声明式套件保持同一「复现存量构造」口径。
    """
    n = case["n"]
    batch = case["batchSize"]
    state = np.random.RandomState(LEGACY_SEED)
    a_real = state.randn(batch, n, n).astype(np.float32)
    a_imag = state.randn(batch, n, n).astype(np.float32)
    a = a_real + 1j * a_imag
    for b in range(batch):
        for i in range(n):
            row_sum = np.sum(np.abs(a[b, i, :])) - np.abs(a[b, i, i])
            a[b, i, i] = (row_sum + state.rand() * 10) * (1 + 1j)
    return {"A": np.ascontiguousarray(a.astype(np.complex64))}


def golden(case, inputs):
    """No CPU reference: the direct batched inverse verdict is backward (per-block A@Ainv)."""
    return {}
```

`gen_inputs` 返回「操作数名 → ndarray」字典，框架按 `cases.json` 中 `inputs.A.file` 写出
`tests/cmatinv_batched/assets/data/input/A_gm.bin`；输入构造逐字节复现旧 `gen_data.py`
（seed 42 的 randn 与逐 batch 对角占优循环消耗同一 RNG 流），保证迁移前后设备消费的输入完全相同。
后向判据不需要 `golden/` 产物，`golden()` 返回空字典即可。

### cmatinv_batched_test.cpp
文件路径：`tests/cmatinv_batched/cmatinv_batched_test.cpp`
主要功能：运行算子测试用例。

真实测试是共享测试头 `tests/utils/complex_solver_test.h` 的薄封装：参数解析后由 `Session` 完成 ACL 初始化、设备/流创建、`aclsolverCreate`/`aclsolverSetStream` 与析构时的逆序释放，`RunBatched` 经 `DataDirectory` 完成「读取 `tests/cmatinv_batched/assets/data/input/A_gm.bin` → 上传 Device → 组装指针数组 → 调用 `aclsolverCmatinvBatched` → 同步 → `CheckInfo` → 下载并写 `assets/data/output/Ainv_gm.bin`」整条链路。

```c++
#include <cstdlib>

#include "../utils/complex_solver_test.h"

int main(int argc, char** argv)
{
    using namespace ComplexSolverTest;
    try
    {
        int device = argc > 1 ? std::atoi(argv[1]) : 0;
        int m = argc > 2 ? std::atoi(argv[2]) : 3;
        int n = m;
        int batch = argc > 3 ? std::atoi(argv[3]) : 2;
        Require(m > 0 && n > 0 && batch > 0, "positive dimensions required");
        Session session(device);
        RunBatched<true>(session, n, batch, "cmatinv_batched");
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << std::endl;
        return 1;
    }
}
```

参数依次为 `设备号、矩阵阶数 n、批量大小 batch`（默认 0、3、2），后两个由 `cases.json` 的用例标量经 `argv` 模板渲染，测试二进制本身**不打印矩阵**：结果校验由公共 runner 的 `inverse_residual` 判据完成。

### CMakeLists.txt
文件路径：`tests/cmatinv_batched/CMakeLists.txt`
主要功能：配置算子测试用例的编译规则。

cmatinv_batched 是 Ascend 950 专属算子（其他架构调用返回 `ARCH_MISMATCH`），测试工程开头用 SoC 门控在不匹配的平台直接跳过：configure 期输出 WARNING 并 `return()`，不生成测试二进制；`cmatinv_batched` 是声明式套件，`--run` 时 `build.sh` 由 runner 按 `st/cases.json` 的 `requires_arch` 跳过（退出码 0），将该算子记为 **Passed** 而非 Failed（见「各 SoC 的算子覆盖概览」）。新建其他 SoC 专属算子的测试时请沿用同款门控，把 `^ascend950` 换成目标 SoC 前缀即可。

```cmake
if(NOT SOC_VERSION_LOWER MATCHES "^ascend950")
    message(WARNING "cmatinv_batched tests require Ascend950, skipping on ${SOC_VERSION_LOWER}")
    return()
endif()

add_executable(cmatinv_batched_test
    cmatinv_batched_test.cpp
)

target_include_directories(cmatinv_batched_test PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    $ENV{LINUX_INCLUDE_PATH}
)

target_link_libraries(cmatinv_batched_test PRIVATE
    ${OPS_SOLVER}
    $ENV{EAGER_LIBRARY_PATH}/libascendcl.so
)
```

### 运行结果示例

`bash build.sh --soc=ascend950 --ops=cmatinv_batched --run` 会命中声明式分支，直接调用公共 runner（数据生成、二进制执行与比对逐用例输出 JSONL，最后一行为汇总）：

```text
{{"op": "cmatinv_batched", "case": "cmatinv_batched_3_2", "profile": "cli", "passed": true, "detail": "...", "comparisons": [{{"operand": "Ainv", "passed": true, "mismatch_rate": 0.0}}]}}
{{"op": "cmatinv_batched", "case": "cmatinv_batched_16_2", "profile": "cli", "passed": true, "detail": "...", "comparisons": [{{"operand": "Ainv", "passed": true, "mismatch_rate": 0.0}}]}}
{{"op": "cmatinv_batched", "summary": true, "cases": 2, "passed": 2, "failed": 0}}
[PASS] cmatinv_batched
```

测试二进制静默执行：共享头 complex_solver_test.h 的 RunBatched 完成读取、上传、调用、同步、info 检查与结果落盘，不打印矩阵；判定细节（`mismatch_rate`、`zero_output_batch` 等）都在 JSONL 记录里。

## 编译说明

以下步骤编译包含 `cmatinv_batched` 及其依赖的 Solver 库和对应测试。

1. 确保已安装CANN开发环境和必要的依赖
2. 在项目根目录下执行编译命令：

```bash
    bash build.sh --soc=ascend950 --ops=cmatinv_batched
```

3. 编译成功后，会在输出目录生成相应的库文件和可执行文件

**注意事项：**
- 确保CANN环境变量已正确设置
- 确保编译器版本与CANN版本兼容
- 如遇到编译错误，请检查头文件路径和库文件路径是否正确
