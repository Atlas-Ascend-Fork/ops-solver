# Host 回归测试

单算子的测试与对应算子放在一起，按用途分三个子目录：

```text
tests/<op>/
├── st/           # 冒烟用例：cases.json（参数 + 精度声明）+ golden.py（数值构造/CPU 参考）
├── ut/           # Host 单元测试：test_host_*.py 及其编译/夹具资产
└── assets/data/  # 声明式冒烟套件生成的数据（fixture_runner 读写的目录）
```

共享数值工具的用例与工具放在 `tests/utils/`，构建、安装等仓库级用例放在 `tests/common/`（这两个目录的
`test_host_*.py` 保持原位，不建 ut/ 子目录）。使用 `test_host_*.py` 标识这组可在无 NPU 设备环境执行的回归。全部由 PR 流水线的 HostUT 门禁全量运行（`.gitcode/workflows/ut_action.yml` → `scripts/ci/run_host_ut.sh`，见 `docs/zh/ci_tests.md`）；`.pre-commit-config.yaml` 仅保留代码格式、拼写与开源合规等提交质量钩子，不承载测试（#1545）。

## 测试清单与运行门禁

| 测试文件 | 覆盖面 | 运行门禁 | PreSmoke 选择锚 |
|---|---|---|---|
| tests/gebrd/ut/test_host_gebrd.py | 双对角约化、正交及酉矩阵生成、步长批量 SVD 参数和工作区（需要 CANN 头文件） | HostUT | src/sgebrd/arch35/bidiagonal_host.h 及测试自身 |
| tests/sgesvdj/ut/test_host_gesvdj.py | Jacobi SVD工作区边界、字节数溢出与指针区间重叠（需要CANN头文件） | HostUT | 共享Host源码及测试自身 |
| tests/sgesvdj/ut/test_host_gesvdj_device.py | Jacobi SVD 设备侧 Magnitude/Divide/ColumnNorm/ApplyRotation/RotatePair/WriteLeft 的非规格化数预缩放与复数相位防冲零回归（含硬件 DAZ/FTZ 与软件 DAZ/FTZ 验证） | HostUT | src/sgesvdj/arch35/gesvdj_scalar.h、src/sgesvdj/arch35/gesvdj_device.h、测试自身 |
| tests/gesvdj_info/ut/test_host_gesvdj_info.py | Jacobi SVD 七个辅助接口的生命周期、参数边界、结果状态与设备指针保护 | HostUT | 辅助接口源码、公共头文件及测试自身 |
| tests/common/test_host_build_path_arguments.py | build.sh 驱动契约：路径含空格的参数保真、CMake 选项 argv 边界、三阶段退出码透传（#214/#445）；tests/*/CMakeLists.txt 的 SoC 门控消息格式与 build.sh Skipped 正则互匹配、门控条件与消息 SoC 族一致（#745）；--run 与 complex_qr 两个 run 脚本导出的 LD_LIBRARY_PATH 前置构建目录且不留尾随空项（#865） | HostUT | build.sh、tests/complex_qr/run_tests.sh、run_package.sh、tests/*/CMakeLists.txt、测试自身 |
| tests/common/test_host_solver_op_selection.py | 单算子、多算子与全量构建的源码范围、架构选择、共享内核和测试依赖 | HostUT | src/CMakeLists.txt, `src/<op>/CMakeLists.txt` |
| tests/common/test_host_build_run_cleanup.py | build.sh --run 在 gen_data.py 中途失败后清理 tests/{op}/data/{input,output,golden}，不残留半成品（#945 回归；最小仓库 + cmake 桩） | HostUT | build.sh、测试自身 |
| tests/common/test_host_ci_smoke.py | PR 变更到算子的增量映射、文档跳过、公共代码回退、复杂 QR 展开，以及 16x16 Spotrf 样例的单次构建、数据生成/执行/校验和逐算子超时（构建桩，不访问 NPU） | HostUT | scripts/ci、.gitcode/workflows、测试自身 |
| tests/common/test_host_solver_smoke.py | 声明式冒烟框架（tests/common/solver_smoke）：st/cases.json 契约校验负例、十一策略精度判据（relative/absolute/residual/lu_residual/pivot/inverse_residual/qr_residual/q_unitary_residual/ormqr_backward_residual/gels_backward_residual/eigen_residual + dtype 默认值）正/负样本、argv 模板注入防护、requires_arch 架构门控（soc→arch 映射）、runner 端到端（桩二进制 + --simulate）与 smoke_suite.sh 分流、24 个真实声明套件与 CMake SOLVER_TEST_ARCH 门控一致性，以及实数 QR 声明后 basic、复数 QR 四件套声明后包运行器第二执行 | HostUT | scripts/ci、.gitcode/workflows、tests/common/solver_smoke、cholesky fixtures、算子 st/cases.json、st/golden.py、测试自身 |
| tests/common/test_host_qr_declared.py | 实数 QR 声明判据与路由：sgeqrf SQRT01 实数阈值/宽矩阵/扰动及非有限拒绝，sorgqr SQRT02 部分反射子与 Q 非法值，sormqr SQRT03 四向乘法、设备显式 Q 不被 CPU Q 替代、op1/Q 非有限拒绝及 runner 对 A/C/tau/Q、side/trans 的文件透传；复数 QR 三门保持 | HostUT | tests/common/solver_smoke、sgeqrf/sorgqr/sormqr 的 st 声明、测试自身 |
| tests/common/test_host_qr_single_reflector.py | Sormqr 和 Cunmqr 单反射的 FP32 投影溢出回归，覆盖左右乘、转置、零 tau 与带填充的 ldc | HostUT | src/utils/qr_single_reflector.h |
| tests/common/test_host_ci_smoke_bom.py | select_ops.py 识别带 UTF-8 BOM 的改动文件列表首行（#1226）：同一路径有无 BOM 均定向到 sgetri，不退化为全量冒烟 | HostUT | scripts/ci/select_ops.py、测试自身 |
| tests/common/test_host_ci_ut_timeout.py | run_host_ut.sh 对 UT_TIMEOUT_SECONDS 零值、超范围整数与前导零十进制值的校验（#1225）：超范围不绕过守卫继续执行，退出码 2 | HostUT | scripts/ci/run_host_ut.sh、测试自身 |
| tests/common/test_host_run_perf_cheevj.py | run_perf.sh 执行 cheevj 性能基准前先生成 1024x1024 输入矩阵 A_gm.bin，且生成失败时立即中止 | HostUT | scripts/ci/run_perf.sh、测试自身 |
| tests/common/test_host_sgetrf_data_cli.py | sgetrf 数据脚本命令行：`gen_data.py`/`verify_result.py` 的 `--help` 用法输出、非法/非正维度干净报错、无参默认 32x32 生成 `input/A_gm.bin` 及 `verify_result.parse_args([])` 默认尺寸（#1528） | HostUT | tests/sgetrf/data/gen_data.py、tests/sgetrf/data/verify_result.py、测试自身 |
| tests/cheevj/ut/test_host_cheevj_2x2_vector_host.py | cheevj host 数值块（2x2 向量差分） | HostUT | src/cheevj/arch22/cheevj_host.cpp、测试自身 |
| tests/cheevj/ut/test_host_cheevj_householder_scalars.py | cheevj Householder 反射标量计算 ComputeReflectorScalars 零列/NaN/Inf 与极大极小值缩放防上/下溢 Host 回归 | HostUT | src/cheevj/arch22/kernel/cheevj_householder_common.inc、cheevj_householder_n1024_impl_part2.inc、测试自身 |
| tests/cheevj/ut/test_host_cheevj_stage16.py | cheevj stage block Jacobi16 的归一化复数模长 StageComplexAbs、StageSqrtApprox(+Inf)、StageMaxFloat NaN 传播与 ComputeStageJacobiRotation 防溢出/下溢 Host 回归 | HostUT | src/cheevj/arch22/kernel/cheevj_stage_block_jacobi16.hpp、cheevj_jacobi_common.inc、测试自身 |
| tests/cholesky/ut/test_host_cholesky_entry.py | 实数 Cholesky 入口的参数和工作区 | HostUT | 对应 Host 实现、测试自身 |
| tests/cpotrf/ut/test_host_cpotrf_guard_and_bad_alloc.py | aclsolverCpotrf 入口校验 A/info Host 指针与对齐，并回归验证 GenerateGemmWork 异常滞留释放策略（0749b97 已防护） | HostUT | src/cpotrf/cpotrf_host.cpp、src/utils/pivot_check.h、测试自身 |
| tests/cholesky/ut/test_host_spotrf_small_inf_pivot.py | SmallFactorKernel（n<=8）校验 !isfinite(d) 拒绝 +Inf 对角元写 NaN 并上报 info=k+1 回归 | HostUT | src/cholesky/arch35/cholesky_simt.cpp、测试自身 |
| tests/cholesky/ut/test_host_spotrf_medium_schur.py | Spotrf 中等阶矩阵的分块更新，覆盖上下三角存储、极小正规数、非紧凑 lda 和未使用三角区保护 | HostUT | src/cholesky/arch35/cholesky_vector.cpp |
| tests/cholesky/ut/test_host_cholesky_overlap_wraparound.py | Cholesky::OverlapBadSlot 对批量矩阵槽位区间上界做 uintptr_t 溢出回绕拦截（覆盖 SpotrfBatched / SpotrsBatched，#1519） | HostUT | src/cholesky/arch35/cholesky_host.cpp、测试自身 |
| tests/cholesky/ut/test_host_cpotrf_nonfinite_pivot.py | Cpotrf/CpotrfBatched 四条主元分解路径拦截 +Inf 非有限对角主元回归校验（#1550） | HostUT | src/cpotrf/arch35/cholesky_factor.cpp、测试自身 |
| tests/cholesky/ut/test_host_cpotri_tiny_products.py | Cpotri 上下三角存储下的微小乘积风险判断与补偿求解（#1762） | HostUT | src/cpotrf/arch35/cholesky_kernels.cpp、cholesky_device.h、cholesky_update.h、测试自身 |
| tests/cholesky/ut/test_host_cholesky_gm_stride_overflow.py | Cholesky::GmRowStrideOverflows 16 位 GM 行间隙边界：间隙 ≤0xffff 保持块拷贝、65536 为首个回退点、单行块数不触发逐行回退（编译期 static_assert + 运行时断言，#1744） | HostUT | src/utils/cholesky/cholesky_config.h、src/utils/cholesky/cholesky_copy_fallback.h、src/cpotrf/arch35/cholesky_factor.cpp、cholesky_panel.cpp、cholesky_schur.cpp、测试自身 |
| tests/cheevj/ut/test_host_cheevj_host_buffer_guard.py | aclsolverCheevj 的 A / W / info 是 Host 缓冲：任一指针指向 Device 内存时入口按参数错误拒绝，不在 Host 侧解引用（含 n=0 时回写 info 之前；逐字抽取入口与参数校验函数在 Host 编译，需要 Host g++，环境缺失自动 skip） | HostUT | src/cheevj/arch22/cheevj_host.cpp、src/utils/pivot_check.h、测试自身 |
| tests/cgeqrf/ut/test_host_cgeqrf_gen_data.py | cgeqrf 声明套件 st/golden.py 的零列注入至少保留一列非零：n=1 不再生成全零矩阵、zero_ratio=1 保留一列、默认比例恰一列（#854）；并校验 st/cases.json 复现 legacy 默认尺寸 | HostUT | tests/cgeqrf/st/golden.py、tests/cgeqrf/st/cases.json、测试自身 |
| tests/cheevj/ut/test_host_cheevj_benchmark_cleanup.py | cheevj_benchmark 提前退出时的资源释放：读不到输入矩阵、算子调用失败两条路径都以非 0 退出，且 `aclInit` / `aclrtSetDevice` / `aclrtCreateStream` / `aclrtMallocHost` / `aclsolverCreate` 申请的资源各释放一次；成功路径仍输出 `[SUMMARY]`（测试程序在 Host 编译，算子与运行时打桩并记录运行时调用；需 g++，环境缺失自动 skip） | HostUT | tests/cheevj/cheevj_benchmark.cpp、tests/utils/test_utils.h、测试自身 |
| tests/cheevj/ut/test_host_cheevj_cli_parse.py | cheevj_test 命令行整数解析（#1009）：neg/negzero 的设备号与主流程的 deviceId / n 严格解析，非数字、残留字符、超出 int32 的值以 1 退出；未传设备号、显式 0 与 n / jobz / uplo 的取值校验行为不变（测试程序在 Host 编译，算子与运行时打桩；需 g++，环境缺失自动 skip） | HostUT | tests/cheevj/cheevj_test.cpp、tests/utils/test_utils.h、测试自身 |
| tests/cheevj/ut/test_host_cheevj_basis_verdict.py | cheevj 声明判据的基校验：公共 compare.eigen_residual 的正交基接受/非正交基拒绝/非有限基拒绝语义、jobz=N 两判据与 aux 跳过、排序/特征值/残差各判据独立判负、README 容差表与 DEFAULT_ACCURACY 一致性、st 声明对未知 jobz/uplo/matrix_kind 的拒绝（#665） | HostUT | tests/common/solver_smoke/compare.py、tests/cheevj/st/cases.json、tests/cheevj/st/golden.py、tests/cheevj/README.md、测试自身 |
| tests/cheevj/ut/test_host_cheevj_structured_residual.py | 结构化夹具特征向量残差校验：公共 apply_hermitian 下单位向量基必须判红、真实特征向量判绿，防止 matrix_kind 声明掩盖错误基；声明结构逐条核验（核验式与直乘一致） | HostUT | tests/common/solver_smoke/compare.py、测试自身 |
| tests/cheevj/ut/test_host_cheevj_jacobi_large_rotation.py | Cheevj large Jacobi 路径的归一化复数模长与旋转参数计算防止 apq^2 / aqq-app / tau^2 溢出及 NaN 吞没在 Host 编译回归 | HostUT | src/cheevj/arch22/kernel/jacobi.hpp、src/cheevj/arch22/kernel/jacobi_large_impl_part1.inc、src/cheevj/arch22/kernel/jacobi_large_impl_part2.inc、测试自身 |
| tests/cheevj/ut/test_host_cheevj_local_scaled_magnitude.py | cheevj 本地路径（n≤2 与 n≤4 闭式解）缩放复数模长：EstimateNorm/absPq/radius/特征向量范数先除后平方防上溢，收敛判据加有限性兜底，幅值超限置 info=1 的 Host 编译回归（#1531） | HostUT | src/cheevj/arch22/kernel/cheevj_jacobi_predicates.hpp、src/cheevj/arch22/kernel/jacobi.hpp、src/cheevj/arch22/kernel/jacobi_local_helpers.inc、src/cheevj/arch22/kernel/jacobi_local_iteration.inc、src/cheevj/arch22/kernel/cheevj_jacobi_common.inc、测试自身 |
| tests/cheevj/ut/test_host_cheevj_tridiag_norm.py | cheevj tridiag NormalizeBatch 先按列最大绝对值缩放并守卫零/非有限列，防止近奇异大/极小/次正规向量归一清零或生成 NaN Host 回归 | HostUT | src/cheevj/arch22/kernel/cheevj_tridiag_inverse.hpp、测试自身 |
| tests/cheevj/ut/test_host_cheevj_sturm_midpoint.py | cheevj Sturm 二分 ComputeMidpoint 改为 0.5*low + 0.5*high 防止大特征值区间中点求和溢出为 ±Inf Host 回归 | HostUT | src/cheevj/arch22/kernel/cheevj_tridiag_sturm.hpp、测试自身 |
| tests/cheevj/ut/test_host_cheevj_local_jacobi_rotation.py | cheevj 本地 Jacobi ComputeLocalJacobiRotation 避免 aqq-app、2*absPq 与 tau^2 溢出并保持酉性 Host 回归 | HostUT | src/cheevj/arch22/kernel/jacobi.hpp、src/cheevj/arch22/kernel/jacobi_local_iteration.inc、测试自身 |
| tests/complex_qr/ut/test_host_complex_qr_runtime.py | 四个复数 QR 入口的设备缓冲与零维边界 | HostUT | 对应 Host 实现、共享 ACL 桩（complex_qr_stubs.py）、测试自身 |
| tests/cungtr/ut/test_host_cungtr.py | Cungtr 的 C 接口签名、工作区、流、参数校验与反射子顺序 | HostUT | include/cann_ops_solver*.h, src/cungtr, src/utils/form_q, tests/cungtr/ut |
| tests/complex_qr/ut/test_host_complex_qr_declared.py | Cungqr/Cunmqr/CCgels 声明判据与路由：复数 Q 同反射子绑定、四方向乘法、方阵/超定残差、B 不变性、负例与 rhs_output 声明契约 | HostUT | tests/common/solver_smoke、tests/cungqr、tests/cunmqr、tests/ccgels 的 st 声明、测试自身 |
| tests/complex_qr/ut/test_host_complex_qr_file_case.py | 三个真实薄文件入口在 Host 桩下执行：Cungqr Q/tau、Cunmqr 四方向与设备显式 Q、CCgels X 与独立 B 回读；失败状态、非法尺寸和资源释放 | HostUT | tests/complex_qr/file_case.h、tests/cungqr/cungqr_test.cpp、tests/cunmqr/cunmqr_test.cpp、tests/ccgels/ccgels_test.cpp、共享 ACL 桩、测试自身 |
| tests/ccgels/ut/test_host_ccgels_niter_host_guard.py | ComplexQrRun / aclsolverCCgels 在写 *niter = 0 前拦截 Device 指针并回写 -12 到 info，避免 Host 侧直接解引用导致崩溃 | HostUT | src/utils/complex_qr/arch35/complex_qr_host.cpp、测试自身 |
| tests/ccgesv/ut/test_host_ccgesv_entry_guards.py | CCgesv 入口守卫与求精编排：真实 Host 源文件在 ACL 桩下编译，设备下发函数替换为计数器；覆盖收敛于第二次评估、首次即收敛、奇异（niter=-3）、残差非有限（niter=-5）、50 次未收敛（niter=-50，dA 写回分解）、工作区与指针守卫的负 dinfo 序号、空问题、niter 指向 Device 内存及查询入口 | HostUT | src/ccgesv/arch35/ccgesv_host.cpp、tests/utils/lu_acl_stub.h、测试自身 |
| tests/common/complex_qr/test_host_complex_qr_devinfo_sentinel.py | numerical_checks.device_factor 的 devInfo 哨兵：算子不写 info 时不得凭清零的新分配内存判过，写入 0 时正常通过（#782） | HostUT | tests/common/complex_qr/numerical_checks.py、tests/complex_qr/smoke.py、contracts.py、测试自身 |
| tests/common/test_host_cmake_repository_setup.py | install_deps.sh 的 CMake 仓库配置与失败路径 | HostUT | install_deps.sh、测试自身 |
| tests/complex_qr/ut/test_host_complex_qr_package_accuracy.py | package_accuracy.load_cases 对空用例集的拒绝（#766） | HostUT | tests/complex_qr/package_accuracy.py、测试自身 |
| tests/common/test_host_gen_version_info.py | gen_version_info.sh 的参数校验、mkdir 失败退出码透传（#189）、version.info 内容；QUICKSTART run 包名示例跟随 OPS_SOLVER_RUN_VERSION（#759） | HostUT | scripts/util/gen_version_info.sh、cmake/version.cmake、docs/QUICKSTART.md、测试自身 |
| tests/common/test_host_install_deps_pip3.py | install_deps.sh 的 pip3 引导：pip3 缺失时先安装 python3-pip、安装后仍缺失则显式报错退出、已有 pip3 时不重复安装（#911 回归；run_command 桩） | HostUT | install_deps.sh、requirements.txt、测试自身 |
| tests/common/test_host_cpack_run_registration.py | CPack External 打包链：.run 注册 + SHA256 校验、makeself/staging 缺失报错 | HostUT | cmake/makeself.cmake、cmake/package.cmake、cmake/third_party/makeself-fetch.cmake、scripts/package/install.sh、测试自身 |
| tests/common/test_host_quickstart_status_table.py | QUICKSTART「常见错误码」表与 cann_ops_solver_common.h 的 ACLSOLVER_STATUS_* 枚举逐项一致（名称集合与数值，#866） | HostUT | include/cann_ops_solver_common.h、docs/QUICKSTART.md、测试自身 |
| tests/utils/test_host_nonfinite_accuracy_verdict.py | 存量算子 verify 脚本的非有限值不被精度容差稀释（#347 口径；已迁移的 sgetrs/cgetrs/cpotrf/cgetrf 改为驱动声明式 golden 与公共 compare 判据，cgetrf 覆盖 lu_residual 后向门/主元范围/零参考退化/溢出硬失败；求逆族 sgetri/cgetri/cgetri_batched/cmatinv_batched 的 #699/#703 回归改跑公共 inverse_residual 门——加宽累乘、整块全零硬失败、非有限/溢出拒绝、单矩阵中等偏差预算边界（#1245）、5e-3/5e-3/1e-4 声明阈值与批量 compare_cli_case 链路；cgeqrf 的 DQRT01/重构/正交三判据、ULP 硬限与 tau 尺寸/非有限硬失败改跑公共 qr_residual 门）；qr_ulp 子集锚 QR 的 ULP 硬限 | HostUT | qr-ulp 锚公共 compare 与测试自身；nonfinite-verdict 锚 sgetrf 的 verify 脚本、sgetrs/cgetrs/cgetrf/cgeqrf 的 st 声明与公共 compare（求逆族 inverse_residual、QR qr_residual 判据同走公共 compare，#699/#703 回归保留）、测试自身 |
| tests/utils/test_host_getrf_verify_gemm.py | getrf 系 LU 重建的 gemm（L@U）BLAS 实现与 master 逐元素实现在方阵/高/扁形状下等价（#781；sgetrf 经 data/verify_result.py、cgetrf 经公共 compare.lu_product）；main 的主元置换（PA=L@U 判过、未重排判败）、越界主元首个下标报错、失配明细 32 条上限与 j 外层 i 内层顺序（#853）；共享比对助手 getrf_verify_utils 的零参考退化/无告警与明细限流排序 | HostUT | tests/sgetrf 的 data/verify_result.py、tests/cgetrf 的 st 声明与公共 compare、tests/utils/getrf_verify_utils.py、src/sgetrf 与 sgetri 的 *_host.cpp、测试自身 |
| tests/xhetrf/ut/test_host_xhetrf.py | Xhetrf 和工作区查询的 C 接口、参数对象、流、地址范围与错误码 | HostUT | include/cann_ops_solver*.h、src/xhetrf、src/utils/aclsolver_params.cpp、tests/xhetrf/ut |
| tests/xsytrf/ut/test_host_xsytrf.py | Xsytrf 和工作区查询的 C 接口、参数对象、流、地址范围与错误码 | HostUT | include/cann_ops_solver*.h、src/xsytrf、src/utils/aclsolver_params.cpp、tests/xsytrf/ut |
| tests/xsytrf/ut/test_host_xsytrf_divide_by.py | Xsytrf Value::DivideBy 独立缩放、无穷分母与非规格化数预缩放（FP32/FP64 实复数及 DAZ/FTZ 模拟）以及 PrepareBlock 非规格化主元零值判定回归 | HostUT | src/xsytrf/kernel/xsytrf_factor.hpp、测试自身 |
| tests/sgetrf/ut/test_host_sgetrf_entry_guards.py | Sgetrf 执行入口的形状、设备缓冲和工作区校验 | HostUT | src/sgetrf/sgetrf_host.cpp、测试自身 |
| tests/common/test_host_real_lu_ranges_oom.py | real_lu::Ranges::Fits 在插入缓存节点发生 std::bad_alloc 时忽略缓存写入并返回，不向 Host 入口泄漏异常（#1507） | HostUT | src/utils/real_lu_runtime.h、测试自身 |
| tests/sgetri_batched/ut/test_host_real_batched_overlimit_info.py | sgetri_batched / smatinv_batched 在 batchSize 超限时仅向 info[0] 写入单槽错误码（#1508） | HostUT | src/sgetri_batched/sgetri_batched_host.cpp、src/smatinv_batched/smatinv_batched_host.cpp、tests/cpotrf/ut/test_host_cpotrf_vector_blocks.py、测试自身 |
| tests/sgetri_batched/ut/test_host_sgetri_batched_small_inv2_scale.py | SmallInverse::InverseTwo 2×2 非对角元按量级选择乘序避免中间上溢/下溢，并守护 L(1,0)==0 更新分支 | HostUT | src/utils/kernel/real_lu_small_inverse.hpp、测试自身 |
| tests/sgetrf/ut/test_host_sgetrf_finite_large_m.py | real_lu_finite_kernel 对 m > 8192 非常规跨步列按 8192 float 分块扫描防 local memory 越界（#1511） | HostUT | src/sgetrf/sgetrf_kernel.cpp、测试自身 |
| tests/sgetrf/ut/test_host_sgetrf_panel_pivot_large_m.py | sgetrf FactorLocalArgMaximum / PanelMaximumIndices 使用动态行数哨兵替代硬编码 8192.0f（#1513） | HostUT | src/utils/kernel/real_lu.hpp、src/sgetrf/real_lu_blocked_kernel.cpp、测试自身 |
| tests/common/complex_qr/test_host_require_diagnostic_location.py | tests/common/complex_qr 共享 require() 的诊断定位 | HostUT | tests/common/complex_qr/*.py、测试自身 |
| tests/common/complex_qr/test_host_complex_qr_runtime_drain.py | Complex QR 共享运行时 Runtime：某次 aclrtFree 失败时 free_all 仍释放其余 Device 分配再抛出首个错误，alloc 拒绝负数长度而不是夹成 32 字节分配（#568） | HostUT | tests/common/complex_qr/runtime.py、测试自身 |
| tests/common/complex_qr/test_host_complex_qr_apply_reference.py | evaluate_apply 的「同反射器」锚定：Cungqr/Cunmqr 共用酉性错误（Q·diag(±1)）必须被拒绝，忠实设备通过（#765） | HostUT | tests/common/complex_qr/numerical_checks.py、测试自身 |
| tests/get_version/ut/test_host_get_version.py | 版本编码、整数溢出、空输出指针、C 接口声明及独立构建的版本宏传递 | HostUT | src/get_version/get_version.cpp, src/utils/aclsolver_version_internal.h, include/cann_ops_solver.h, cmake/version.cmake, tests/get_version/get_version_test.cpp, tests/cholesky/CMakeLists.txt, tests/common/host_api.py |
| tests/common/test_host_solver_handle.py | Solver 句柄和流接口的空指针、设备指针和流绑定检查 | HostUT | src/utils/aclsolver_auxiliary.cpp、测试自身 |
| tests/common/test_host_deterministic_mode.py | 确定性模式接口：公开头文件枚举与原型、默认值、Set/Get 往返、非法枚举、空句柄与空/Device 输出指针守卫 | HostUT | src/utils/aclsolver_auxiliary.cpp、include/cann_ops_solver.h、include/cann_ops_solver_common.h、测试自身 |
| tests/common/test_host_irs_infos.py | IRS 结果信息接口：创建/销毁、默认值、Niters/OuterNiters/MaxIters 查询、残差历史请求与查询、空/Device 输出指针、环境与 SoC 检查、非 950 构建桩返回，以及内部求解结果写入/重置、残差历史分配与布局、失败清理和分配失败 | HostUT | src/irs_infos/irs_infos.cpp、src/irs_infos/aclsolver_irs_infos_internal.h、include/cann_ops_solver.h、include/cann_ops_solver_common.h、测试自身 |
| tests/get_property/ut/test_host_get_property.py | 版本解析与范围、C 头文件、直接编译生产源码验证无 ACL Runtime 的版本查询和参数校验 | HostUT | include/cann_ops_solver.h, include/cann_ops_solver_common.h, cmake/version.cmake, src/get_property/get_property.cpp, src/utils/aclsolver_version_internal.h, tests/get_property/get_property_test.cpp, tests/common/host_api.py |
| tests/common/test_host_solver_params_logger.py | 参数对象与日志接口：Create/Destroy/SetAdvOptions 的空指针、Device 指针、越界取值校验，未创建或已销毁的指针不被访问；日志默认关闭、级别与掩码过滤、文件与回调输出、ForceDisable 后不再输出；OpenFile 拒绝空字符串、符号链接、FIFO 和 /dev/null，设置 FD_CLOEXEC，ForceDisable 关闭库打开的日志文件、清空回调且不关闭调用方文件，禁用后 OpenFile 不创建或清空文件；环境变量日志路径拒绝无读端或带读端 FIFO，整数解析拒绝前导空白、正负号和尾随字符；错误上报函数在日志开启时送达回调；API 跟踪与错误日志带有接口名；环境变量开启日志（含进程号替换，非法取值被忽略）；用户回调内再次调用本库接口不死锁；调用方持有标准输出流锁时调用本库接口不死锁（生产源文件与逐字抽取的 ReportError 在 Host 编译，每个场景独立进程并带超时，需 g++，环境缺失自动 skip） | HostUT | src/utils/aclsolver_params.cpp、src/utils/aclsolver_params.h、src/utils/aclsolver_logger.cpp、src/utils/aclsolver_logger.h、src/utils/aclsolver_scratch.cpp、src/utils/aclsolver_auxiliary.cpp、tests/common/acl_device_pointer_stub.h、测试自身 |
| tests/common/test_host_framework_lapack.py | C++ 一致性测试基础库的主机自检。覆盖四种类型的 xGETRF、奇异矩阵 info、LU 残差、异常值和列下标越界，四种类型的 xGESV 参考求解和求解结果的残差检查。检查 SGESVD 和 CGESVD 的三种输出形状、V/V^H 转换、酉性和重构。验证 DSYEV 的下三角读取、空矩阵和尺寸校验，以及对称特征值分解的四项残差检查能否识别错误结果和非有限值。输出链接的 LAPACK 版本并核对指定版本。缺少 g++ 或系统 LAPACK 时跳过 | HostUT | tests/common/framework/selfcheck.cpp、tests/common/framework/src/lapack_reference.cpp、tests/common/framework/include/solver_test/、测试自身 |
| tests/common/test_host_real_lu_context_workspace.py | ContextWorkspace 单一入口 nullptr 守卫（移除后段不可达重复分支并在 Host 验证 HANDLE_IS_NULLPTR / NOT_INITIALIZED 返回） | HostUT | src/utils/real_lu_runtime.h、测试自身 |
| tests/cgetri/ut/test_host_cgetri_entry_guards.py | Cgetri 与工作区查询的入参、状态码和输出哨兵 | HostUT | cgetri Host 实现、共享 ACL 桩、测试自身 |
| tests/xhetrs/ut/test_host_xhetrs.py | Xhetrs 求解和工作区查询的 C 接口、主元、工作区、错误码与双精度结果 | HostUT | include/cann_ops_solver*.h, src/xhetrs, src/utils/bunch_kaufman, tests/xhetrs/ut, tests/common/bunch_kaufman |
| tests/complex_solver/ut/test_host_complex_lu_entry_guards.py | Cgetrf/Cgetri 及批量求逆入口的缓冲区重叠和边界 | HostUT | 复数 LU 族 Host 实现、共享 ACL 桩、测试自身 |
| tests/complex_solver/ut/test_host_complex_lu_dma_stride.py | Complex LU 共享列跨步 DMA 助手 LoadComplexColumns/StoreComplexColumns 在 DataCopyExtParams 16 位步长上限（65535 字节）处的单次/逐列回退行为（需 Host C++17 编译器，缺失自动 skip） | HostUT | src/utils/complex_solver_dma.hpp、5 处 Complex LU 内核与测试自身 |
| tests/complex_solver/ut/test_host_complex_solver_release_safety.py | CompleteGetri 与 ReadPointerArrays/ValidateMatrices 在流同步失败时滞留 pinned Host 暂存（不释放可能在途 DMA 缓冲），同步成功后再释放（#958；逐字抽取生产函数在 Host 编译执行，需 Host g++，环境缺失自动 skip） | HostUT | src/utils/complex_solver_host.h、测试自身 |
| tests/complex_solver/ut/test_host_complex_solver_verdict_finiteness.py | complex_solver_test 的残差判据须拒绝非有限设备输出：LuResidual/InverseResidual 用 std::max 逐列归约，NaN 列被静默丢弃、设备输出全非有限时残差归零判 PASS（整文件包含后在 Host 编译执行纯判定函数，需 Host g++，环境缺失自动 skip） | HostUT | tests/complex_solver/complex_solver_test.cpp、tests/complex_solver/ut/ 全目录、tests/common/lu_cli_program.py 与 acl_transport.py、测试自身 |
| tests/cholesky/ut/test_host_cholesky_runner_init.py | 验证 Cholesky runner 初始化失败时本地资源的清理（仅 Host） | HostUT | tests/cholesky/runner.py、测试自身 |
| tests/cholesky/ut/test_host_cholesky_readme_counts.py | tests/cholesky/README.md 三处用例计数守卫：runner 用例数 ↔ CMake --sizes/接口数、destroy 回归「N cases PASS」↔「N 项」（编译运行需 CANN 头文件，缺失自动 skip，#760） | HostUT | tests/cholesky/README.md、CMakeLists.txt、runner.py、destroy_test.cpp、test_lapack_residual.py、测试自身 |
| tests/common/test_host_uninstall_deletion_status.py | scripts/package/install.sh 卸载的删除完整性与失败边界 | HostUT | scripts/package/install.sh、测试自身 |
| tests/common/test_host_install_confirmation.py | install.sh 非静默模式的确认读取：stdin 关闭时明确报错并退出 1（不再无提示退出），回答 n 时不安装，卸载同理 | HostUT | scripts/package/install.sh、测试自身 |
| tests/common/test_host_short_input.py | cheevj_test / cgeqrf_test / cpotrf_test 读取输入矩阵后校验 ReadFile 实际读取字节数：输入文件短于矩阵应有字节数时以非 0 退出并报告读取失败，完整输入仍返回 0（在 Host 编译测试程序，算子与运行时打桩；需要 Host g++，环境缺失自动 skip） | HostUT | tests/cheevj/cheevj_test.cpp、tests/cgeqrf/cgeqrf_test.cpp、tests/cpotrf/cpotrf_test.cpp、tests/utils/test_utils.h、共享 CLI 测试桩与编译辅助、测试自身 |
| tests/cheevj/ut/test_host_cheevj_fixed_nonfinite.py | cheevj fixed-host ProbesReconstruct、OrthonormalizeCluster 与 OrthonormalizeEigenvalueClusters 拒绝 NaN / Inf 并阻断误放行 Host 回归 | HostUT | src/cheevj/arch22/cheevj_fixed_host.inc、测试自身 |
| tests/common/test_host_lu_cli_parse.py | cgetrf / cgetri / cgetri_batched / cmatinv_batched / sgetrf_subnormal_pivot 测试程序的命令行整数严格解析：非整数参数（如 32x、0x）以非 0 退出并报告参数，不再被 std::atoi 截成前缀数字继续执行（程序在 Host 编译，运行时与算子打桩；需要 Host g++，环境缺失自动 skip） | HostUT | tests/ 下的 *_test.cpp 与 *_test*.h（含这五个程序及其包含的 tests/utils/complex_solver_test.h、tests/sgetrf/real_lu_test_common.h）、测试自身 |
| tests/cgetri_batched/ut/test_host_cgetri_batched_factor_info.py | CgetriBatched 启动求逆前检查每个 Cgetrf 的 devInfo | HostUT | tests/cgetri_batched/cgetri_batched_test.cpp、共享 LU 入口桩、测试自身 |
| tests/cgetri_batched/ut/test_host_cgetri_batched_tiny_inverse_two.py | TinyInverseTwo 非对角元 ComputeTinyUpperInverseOffDiag 按量级动态选择除序避免中间溢出/下溢，并守护零 lower 分支 | HostUT | src/utils/complex_solver_tiny.hpp、src/utils/complex_solver_register.hpp、src/utils/complex_solver_kernel.hpp、测试自身 |
| tests/cgeqrf/ut/test_host_cgeqrf_cli.py | cgeqrf_test 拒绝非法命令行参数和尺寸溢出，并报告非零 devInfo | HostUT | tests/cgeqrf/cgeqrf_test.cpp、共享 CLI 测试桩与编译辅助、测试自身 |
| tests/cgeqrf/ut/test_host_cgeqrf_make_householder.py | HouseholderQR_VEC::MakeHouseholder 与 FactorColumnHead/Peer 避免 x0^2 预平方溢出、下溢及零列除零 NaN 在 Host 编译回归 | HostUT | src/cgeqrf/kernel/householder_vec.hpp、src/cgeqrf/kernel/householder_vec_impl.hpp、测试自身 |
| tests/cgeqrf/ut/test_host_cgeqrf_reflector_nan.py | cgeqrf arch35 ReflectorBody 用 MaxPropagateNaN 替代 fmaxf 传播尾项、warp 归约与对角线 NaN Host 回归 | HostUT | src/cgeqrf/arch35/cgeqrf_device_helpers.h、测试自身 |
| tests/cgeqrf/ut/test_host_cgeqrf_vec2_scaled_norm.py | HouseholderQR_VEC2 列范数先除后平方：大元素（\|v\|≥~1.845e19）不再把 norm_2 推到 +Inf，标量推导与 raw 口径等值且无上溢的 Host 编译回归（#1530） | HostUT | src/cgeqrf/kernel/householder_vec2.hpp、测试自身 |
| tests/utils/test_host_read_binary_strict.py | read_binary_strict 的字节对齐 + expected_count 校验 | HostUT | tests/utils/verify_utils.py、测试自身 |
| tests/utils/cholesky/test_host_cholesky_fixture_counts.py | cholesky fixtures 防回归：README「五个接口共 N 条」与 case_specs 总数一致、zip 配对两侧长度相等（#744） | HostUT | tests/utils/cholesky/fixtures.py、tests/utils/cholesky/README.md、测试自身 |
| tests/utils/test_host_compare_and_report.py | compare_and_report 的 eps 双条件整体比对（#612 向量化语义） | HostUT | tests/utils/lu_verify_utils.py、测试自身 |
| tests/cgetrf/ut/test_host_cgetrf_entry_guards.py | Cgetrf 的入参及工作区查询 | HostUT | 对应 Host 实现、测试自身 |
| tests/cgetrf/ut/test_host_cgetrf_dist_recip.py | cgetrf 分布式面板 ComplexRecipSafe 拆除法防大枢轴溢出、NaN 传播与 Inf/Normalize 枢轴守护 Host 回归 | HostUT | src/cgetrf/cgetrf_distributed_kernel.cpp、测试自身 |
| tests/cgetrf/ut/test_host_cgetrf_prepared_divisor_subnormal.py | PrepareDivisor / PreparedDivide / BroadcastDivisor 次正规复数除数预缩放并传递 prescaled 标志 Host 回归 | HostUT | src/utils/complex_solver_kernel.hpp、src/utils/complex_solver_register.hpp、src/cgetrf/cgetrf_kernel.cpp、测试自身 |
| tests/utils/test_host_solve_lu.py | forward/backward/solve_lu 的 LU 参考解计算 | HostUT | tests/utils/lu_verify_utils.py、测试自身 |
| tests/irs_params_create/ut/test_host_irs_params_create.py | aclsolverDnIRSParamsCreate 的创建、默认值和 Host 输出指针 | HostUT | src/irs_params_create/irs_params_create.cpp, src/utils/irs_params/aclsolver_irs_params_checks.h, src/utils/irs_params/aclsolver_irs_params_internal.h, include/cann_ops_solver.h, include/cann_ops_solver_common.h, tests/common/irs_params/fixtures.py, tests/irs_params_create/irs_params_create_test.cpp |
| tests/irs_params_destroy/ut/test_host_irs_params_destroy.py | aclsolverDnIRSParamsDestroy 的正常销毁、运行时环境失效后释放、空句柄和对象隔离 | HostUT | src/irs_params_destroy/irs_params_destroy.cpp, src/utils/irs_params/aclsolver_irs_params_checks.h, src/utils/irs_params/aclsolver_irs_params_internal.h, include/cann_ops_solver.h, include/cann_ops_solver_common.h, tests/common/irs_params/fixtures.py, tests/irs_params_destroy/irs_params_destroy_test.cpp |
| tests/irs_params_set_solver_precisions/ut/test_host_irs_params_set_solver_precisions.py | aclsolverDnIRSParamsSetSolverPrecisions 的精度初始状态与 100 组主精度、最低精度组合的写入和切换 | HostUT | src/irs_params_set_solver_precisions/irs_params_set_solver_precisions.cpp, src/utils/irs_params/aclsolver_irs_params_checks.h, src/utils/irs_params/aclsolver_irs_params_internal.h, include/cann_ops_solver.h, include/cann_ops_solver_common.h, tests/common/irs_params/fixtures.py, tests/irs_params_set_solver_precisions/irs_params_set_solver_precisions_test.cpp |
| tests/irs_params_set_refinement_solver/ut/test_host_irs_params_set_refinement_solver.py | aclsolverDnIRSParamsSetRefinementSolver 的迭代改进方法和非法枚举 | HostUT | src/irs_params_set_refinement_solver/irs_params_set_refinement_solver.cpp, src/utils/irs_params/aclsolver_irs_params_checks.h, src/utils/irs_params/aclsolver_irs_params_internal.h, include/cann_ops_solver.h, include/cann_ops_solver_common.h, tests/common/irs_params/fixtures.py, tests/irs_params_set_refinement_solver/irs_params_set_refinement_solver_test.cpp |
| tests/irs_params_set_tol/ut/test_host_irs_params_set_tol.py | aclsolverDnIRSParamsSetTol 的外层容差在设置精度前后的行为、正负零和非有限值 | HostUT | src/irs_params_set_tol/irs_params_set_tol.cpp, src/utils/irs_params/aclsolver_irs_params_checks.h, src/utils/irs_params/aclsolver_irs_params_internal.h, include/cann_ops_solver.h, include/cann_ops_solver_common.h, tests/common/irs_params/fixtures.py, tests/irs_params_set_tol/irs_params_set_tol_test.cpp |
| tests/irs_params_set_tol_inner/ut/test_host_irs_params_set_tol_inner.py | aclsolverDnIRSParamsSetTolInner 的内层容差在设置精度前后的行为、正负零和非有限值 | HostUT | src/irs_params_set_tol_inner/irs_params_set_tol_inner.cpp, src/utils/irs_params/aclsolver_irs_params_checks.h, src/utils/irs_params/aclsolver_irs_params_internal.h, include/cann_ops_solver.h, include/cann_ops_solver_common.h, tests/common/irs_params/fixtures.py, tests/irs_params_set_tol_inner/irs_params_set_tol_inner_test.cpp |
| tests/irs_params_set_max_iters/ut/test_host_irs_params_set_max_iters.py | aclsolverDnIRSParamsSetMaxIters 的总迭代上限和内层上限联动 | HostUT | src/irs_params_set_max_iters/irs_params_set_max_iters.cpp, src/utils/irs_params/aclsolver_irs_params_checks.h, src/utils/irs_params/aclsolver_irs_params_internal.h, include/cann_ops_solver.h, include/cann_ops_solver_common.h, tests/common/irs_params/fixtures.py, tests/irs_params_set_max_iters/irs_params_set_max_iters_test.cpp |
| tests/irs_params_set_max_iters_inner/ut/test_host_irs_params_set_max_iters_inner.py | aclsolverDnIRSParamsSetMaxItersInner 的内层迭代上限和越界保护 | HostUT | src/irs_params_set_max_iters_inner/irs_params_set_max_iters_inner.cpp, src/utils/irs_params/aclsolver_irs_params_checks.h, src/utils/irs_params/aclsolver_irs_params_internal.h, include/cann_ops_solver.h, include/cann_ops_solver_common.h, tests/common/irs_params/fixtures.py, tests/irs_params_set_max_iters_inner/irs_params_set_max_iters_inner_test.cpp |
| tests/irs_params_get_max_iters/ut/test_host_irs_params_get_max_iters.py | aclsolverDnIRSParamsGetMaxIters 的上限读回和 Host 输出指针 | HostUT | src/irs_params_get_max_iters/irs_params_get_max_iters.cpp, src/utils/irs_params/aclsolver_irs_params_checks.h, src/utils/irs_params/aclsolver_irs_params_internal.h, include/cann_ops_solver.h, include/cann_ops_solver_common.h, tests/common/irs_params/fixtures.py, tests/irs_params_get_max_iters/irs_params_get_max_iters_test.cpp |
| tests/common/test_host_pre_commit_hooks.py | 精简后的 .pre-commit-config.yaml 约定守卫（#1545）：质量/合规钩子不缺失、不重复，测试钩子不得回流；本 README 登记行完整且运行门禁列均为 HostUT，英文镜像 tests/README_en.md 的登记行须与中文表双向一致、登记路径真实存在且门禁列均为 HostUT；prepare_makeself.sh 的 makeself URL/SHA256 与 cmake/third_party/makeself-fetch.cmake 一致（#785 迁移）；原钩子锚定的判定/实现资产在 select_ops.py 规则下必触发冒烟（PreSmoke 覆盖固化）；README「全量」命令不按 test_host_*.py 过滤（防止漏跑非同名 Host 套件） | HostUT | .pre-commit-config.yaml、scripts/ci/prepare_makeself.sh、scripts/ci/select_ops.py、cmake/third_party/makeself-fetch.cmake、tests/README_en.md、tests/common/test_host_cpack_hook_cache_guard.py（残留检查）、测试自身 |
| tests/complex_qr/ut/test_host_complex_qr_readme_build_type.py | tests/complex_qr/README.md 的 cmake 命令与「空 CMAKE_BUILD_TYPE」说明守卫（根 CMakeLists.txt 会把空值强制为 Release） | HostUT | CMakeLists.txt、tests/complex_qr/README.md、测试自身 |
| tests/common/test_host_test_readme_soc_examples.py | 测试 README 中带 `--run` 的 build.sh 示例，其 `--soc` 须与 `tests/<op>/CMakeLists.txt` 的 SoC 门控一致（950 专属 / A2/A3 专属；--run 经 run_tests.sh 的目录除外） | HostUT | `tests/<op>/README.md`、`tests/<op>/CMakeLists.txt`、测试自身 |
| tests/cholesky/ut/test_host_complex_cholesky_batched_entry.py | 复数批量 Cholesky 入口的指针数组和 info，及指针表/元素矩阵重叠校验（issue #1767：写写与写读重叠拒绝、读-读放行） | HostUT | 对应 Host 实现、测试自身 |
| tests/cholesky/ut/test_host_cholesky_scratch_stream_guard.py | Cholesky::AcquireScratch 的空流守卫先于零工作区早退：未绑定流的 handle 在零工作区形状下同样返回 INVALID_VALUE，已绑定流时零工作区不分配、非零工作区分配并可复用（逐字抽取生产函数在 Host 编译执行，需 Host g++，环境缺失自动 skip） | HostUT | src/utils/aclsolver_scratch.cpp、测试自身 |
| tests/cholesky/ut/test_host_cholesky_gen_data_cli.py | tests/cholesky 样例 data/gen_data.py 的 `--help` / 非法参数零副作用退出与 `output/` 非测试文件保护守卫（#959；Cholesky 族其余目录已迁入声明式框架，由 test_host_solver_smoke.py 覆盖） | HostUT | tests/utils/cholesky/fixtures.py、tests/cholesky/data/gen_data.py、测试自身 |
| tests/spotrf/ut/test_host_spotrf_test_info_and_cli.py | spotrf_test 对非零 info 拒写输出并非零退出、保留 A2/A3 *info=0 语义，以及单字符 uplo 与多余命令行参数校验 | HostUT | tests/spotrf/spotrf_test.cpp、tests/utils/test_utils.h、tests/utils/acl_runtime_guard.h、include/cann_ops_solver*.h、测试自身 |
| tests/syevj/ut/test_host_syevj_info.py | SyevjInfo 创建、配置、单矩阵与批量结果查询、分配失败和设备指针保护 | HostUT | src/utils/jacobi/syevj_info.cpp、src/utils/jacobi/syevj_info_internal.h、tests/syevj/ut/syevj_info_test.cpp、测试自身 |
| tests/cheevj/ut/test_host_dn_cheevj.py | DnCheevj 工作区查询和求解接口的 C 函数签名 | HostUT | include/cann_ops_solver.h, tests/common/host_api.py |
| tests/cheevj_batched/ut/test_host_cheevj_batched.py | CheevjBatched 的 C 接口签名和复数矩阵的分组、尾轮与工作区上限 | HostUT | include/cann_ops_solver.h, src/utils/jacobi/jacobi_batch_plan.h, tests/common/host_api.py |
| tests/syevj_batched/ut/test_host_syevj_batched.py | SsyevjBatched 工作区查询和求解接口的 C 函数签名 | HostUT | include/cann_ops_solver.h, tests/common/host_api.py |
| tests/common/test_host_getrs_entry_guards.py | Sgetrs 和 Cgetrs 的入参、流和主元 | HostUT | 对应 Host 实现、测试自身 |
| tests/utils/test_host_load_pivots.py | load_pivots 的 1-based 主元校验 | HostUT | tests/utils/lu_verify_utils.py、测试自身 |
| tests/sgetri/ut/test_host_sgetri_entry_guards.py | Sgetri 的形状、设备指针和工作区 | HostUT | 对应 Host 实现、测试自身 |
| tests/sgetri/ut/test_host_sgetri_blocked_scale.py | Sgetri 单块求逆在大主元下保留上三角逆的中间结果（#1755） | HostUT | src/sgetri/real_lu_blocked_inverse_kernel.cpp、测试自身 |
| tests/sgetri/ut/test_host_sgetri_inverse_two_scale.py | RealLuKernel 2x2 求逆 ComputeUpperInverseOffDiag 避免中间乘积上溢/下溢并守卫零 lower Host 回归 | HostUT | src/utils/kernel/real_lu_inverse.hpp、测试自身 |
| tests/utils/test_host_contract_warning.py | contract_warning 超限提示 + resolve_data_dir 双布局 | HostUT | tests/utils/lu_verify_utils.py、测试自身 |
| tests/utils/test_host_run_cli.py | run_cli 的退出码语义（True→0 / False/异常→1） | HostUT | tests/utils/lu_verify_utils.py、测试自身 |
| tests/common/test_host_cmake_test_env_fallback.py | tests/CMakeLists.txt 对 build.sh 专有环境变量的回退：直接调用 cmake（未经 build.sh）时 LINUX_INCLUDE_PATH / EAGER_LIBRARY_PATH 回退到 CANN 安装路径，build.sh 导出的值优先，CANN 路径未知时保持为空（探针工程 add_subdirectory 仓库 test 目录后回显变量）；指定 FETCHCONTENT_SOURCE_DIR_CATLASS 时 CATLASS 头文件目录从所选源码目录导出 | HostUT | tests/CMakeLists.txt、cmake/third_party/catlass-fetch.cmake、测试自身 |
| tests/utils/test_host_l1norm.py | l1norm 列绝对值和最大值 | HostUT | tests/utils/lu_verify_utils.py、测试自身 |
| tests/utils/test_host_verify_rejects_zero_output.py | 遗留 sgetrf 的 verify 对全零输出必败（非零退出、无 Traceback、带判定失败标记；已迁移算子的全零拒绝改由各策略公共判据守护，cheevj 的零特征值/零基由 compare.eigen_residual 覆盖，#747）；含 gen_data 非法尺寸、默认尺寸一致性与 cholesky 数据钩子契约 | HostUT | tests/*/data/gen_data.py、verify_result.py、tests/utils/*.py、测试自身 |
| tests/complex_solver/ut/test_host_complex_divide_range.py | complex_solver_kernel/register 与 cgetrf kernel 的复数除法值域在 Host 逐字执行（需 g++ 与 CANN 头文件，环境缺失或 UBSan 运行库缺失自动 skip） | HostUT | src/utils/complex_solver_kernel.hpp、complex_solver_register.hpp、src/cgetrf/cgetrf_kernel.cpp、测试自身 |
| tests/complex_solver/ut/test_host_complex_pivot_range.py | complex_solver_kernel/register/row_register 与 cgetrf kernel 的主元评分路径在 CPU 线程交换下执行（-fsanitize=undefined；需 g++ 与 CANN 头文件，环境缺失或 UBSan 运行库缺失自动 skip，#695） | HostUT | 同上 + src/utils/complex_solver_row_register.hpp、测试自身 |
| tests/cholesky/ut/test_host_complex_cholesky_entry.py | 复数 Cholesky 分解和求逆入口 | HostUT | 对应 Host 实现、测试自身 |
| tests/cpotrf/ut/test_host_cpotrf_vector_blocks.py | cpotrf 的 VectorBlocks 平台/核数守卫：平台单例未初始化、AIV 核数非正、task 数非正时至少返回 1 个 block，不下发无效 blockDim（#940 回归；逐字抽取生产函数在 Host 编译执行，需 Host g++，环境缺失自动 skip） | HostUT | src/cpotrf/arch35/cholesky_device.h、测试自身 |
| tests/cpotrf/ut/test_host_cpotrf_nan_pivot_guard.py | cpotrf FactorSmallPivot 与 FactorDiagonalVF 对 NaN 主元必须判败返回非零 info 的 Host 回归 | HostUT | src/cpotrf/arch35/cholesky_factor.cpp、测试自身 |
| tests/cpotrf/ut/test_host_cpotrf_inverse_diagonal_reciprocal.py | cpotrf InvertTilesVF 对角线取倒数防护（issue #1766）：零对角返回 NaN、次正规分母先放大 0x1p24f 再相除，双份 Host 回放（普通 + FtzFloat 断言除法不触碰未缩放次正规）在 -O0/-O2 下对照双精度参考 | HostUT | src/cpotrf/arch35/cholesky_native.cpp、tests/cpotrf/ut/…（Host 回放，缺编译器自动 skip） |
| tests/cpotrf/ut/test_host_cpotrf_refine_scalar_root.py | cpotrf RefineScalarRoot (SIMT) 与 RefineFactorRoot (SIMD) 使用 IEEE 位偏置预缩放 2^80 并按 2^-40/2^40 还原，规避全链路 DAZ/FTZ 冲零 Host 回归 | HostUT | src/cpotrf/arch35/cholesky_factor.cpp、src/utils/cholesky/cholesky_update.h、src/utils/cholesky/cholesky_config.h、测试自身 |
| tests/cpotrf/ut/test_host_cpotrf_null_handle_order.py | aclsolverCpotrf / RunInPlace / aclsolverCpotrfBatched 先校验 handle 非空并返回 NOT_INITIALIZED，避免误先触发 Host info 的 DeviceSpan 报错 | HostUT | src/cpotrf/arch35/cpotrf.cpp、src/cpotrf_batched/arch35/cpotrf_batched.cpp、测试自身 |
| tests/common/test_host_getrs_cleanup.py | getrs Host 源码全量故障注入：copy/memset/enqueue/sync 失败路径逐一独占回收（需 Host g++，环境缺失自动 skip） | HostUT | src/sgetrs、src/cgetrs、real_lu_common/complex_solver_host/host_common 头文件、测试自身 |
| tests/sgetrs/ut/test_host_sgetrs_gemm_empty_block.py | sgetrs MatmulCustom::Process 空块守卫：realBlockM/N/K 为非正数时直接返回避免 CalcBaseShapes 除零（-O0/-O2） | HostUT | src/sgetrs/kernel/gemm.hpp、测试自身 |
| tests/common/test_host_check_finite_launch.py | CheckFinite 发射状态消费与 flags 归零兜底故障注入：发射失败不回拷未初始化标记、不误拒合法输入（#1182；需 Host g++，环境缺失自动 skip） | HostUT | src/utils/real_lu_common.h、测试自身 |
| tests/common/test_host_real_qr_lwork.py | 实数 QR 与最小二乘工作区查询的 Host 输出指针 | HostUT | 对应 Host 实现、测试自身 |
| tests/common/test_host_doc_line_references.py | docs/zh 返回值表 21 处「文件:行号」引用在 ±2 行容差内仍指向被引代码（#763） | HostUT | src/utils 下的公共头、各算子 arch35 目录（含 sgeqrf）与 sgetrf/sgetri 的 host.cpp、docs/zh/*.md、测试自身 |
| tests/complex_solver/ut/test_host_complex_lu_lwork_host_guard.py | aclsolverCgetrf_bufferSize / Cgetri_bufferSize 复用 ComplexSolver::HostOutput 拒绝 Device 侧 Lwork 指针防解引用崩溃回归 | HostUT | src/utils/complex_solver_host.h、src/cgetrf/cgetrf_host.cpp、src/cgetri/cgetri_host.cpp、测试自身 |
| tests/cholesky/ut/test_host_complex_cholesky_release_safety.py | Cholesky::DownloadPointerArrays / CheckBatchedArraySpans 在流同步失败时滞留在途 pinned Host 指针表防 UAF 回归 | HostUT | src/utils/cholesky/cholesky_span.h、src/cpotrf_batched/arch35/cpotrf_batched.cpp、src/cpotrs_batched/arch35/cpotrs_batched.cpp、测试自身 |
| tests/common/test_host_real_qr_entry_guards.py | 实数 QR 族的形状、查询和工作区 | HostUT | 对应 Host 实现、测试自身 |
| tests/sormqr/ut/test_host_sormqr_accuracy_verdict.py | sormqr_test 整个 TU 在 Host 编译并直接调用判据函数：被测输出 op1 或显式 Q 含 NaN / Inf 时 SQRT03 判据须判失败，CPU 参考输出仍判通过（需要 Host C++17 编译器，环境缺失自动 skip） | HostUT | tests/sormqr/sormqr_test.cpp、tests/utils/qr_file_case.h、tests/utils/qr_test_utils.h、tests/utils/test_utils.h、测试自身 |
| tests/sgeqrf/ut/test_host_sgeqrf_failure_verdicts.py | sgeqrf_test 整个 TU 在 Host 编译并直接调用：tau 或被测 A 含 NaN / Inf 时 SQRT01 的 ratio 非有限，GeqrfSweepVerify / GeqrfJudgeRep 判失败（#1028 的回归）；perf 模式下执行入口返回错误或流同步失败时 RunPerf 返回非 0（!811 的回归） | HostUT | tests/sgeqrf/sgeqrf_test.cpp、tests/utils/qr_file_case.h、tests/utils/qr_test_utils.h、测试自身 |
| tests/sgeqrf/ut/test_host_sgeqrf_larfg_scaled.py | QrCore::LarfgScaled 的极小/次正规 cmax 防倒数溢出与极大 denUnit 分母定标缩放在 Host 编译回归 | HostUT | src/sgeqrf/kernel/householder.hpp、测试自身 |
| tests/sgels/ut/test_host_sgels_accuracy_verdict.py | SSgels 测试 TU 整体编译：非有限解和残差必须判 FAILED（-O0/-O2 双档；需要 C++17 编译器与 CANN 头文件，环境缺失或 UBSan 运行库缺失自动 skip） | HostUT | tests/sgels/sgels_test.cpp、tests/utils/test_utils.h、tests/sgels/ut/sgels_accuracy、测试自身 |
| tests/sgels/ut/test_host_sgels_pointer_guards.py | aclsolverSSgels 的 dinfo 设备指针与 niter Host 指针前置校验：拒绝 Host/未注册 dinfo 与 Device niter（含坏形状与空问题快速路径） | HostUT | src/sgels/arch35/sgels_host.cpp、测试自身 |
| tests/sgels/ut/test_host_sgels_trsm_divide.py | sgels TrsmSolveOneCol SafeTrsmDivide 保留 ±0.0f 无穷符号并用位偏置预缩放规避 DAZ/FTZ 次正规冲零 Host 回归 | HostUT | src/sgels/kernel/trsm_mix.hpp、测试自身 |
| tests/utils/test_host_qr_sweep.py | QR 扫描清单没有可用行时报错，合法行可进入回调 | HostUT | tests/utils/qr_test_utils.h、tests/sgels/ut/sgels_accuracy、测试自身 |
| tests/utils/test_host_qr_file_case.py | 实数 QR 文件模式公共头在 Host 编译执行：严格整数解析、行/列主序双向转换、文件字节数与零形状拒绝、padding 非有限不影响实际写出区域；并编译 sorgqr_test 整个 TU，以 Host 桩执行 --files 的输入、设备 Org2r、Q/tau 写出和非法参数路径 | HostUT | tests/utils/qr_file_case.h、qr_test_utils.h、test_utils.h、tests/sorgqr/sorgqr_test.cpp、src/sgeqrf/kernel/householder.hpp、共享 ACL 夹具、测试自身 |
| tests/complex_solver/ut/test_host_residual_test_cli.py | residual_test 的 --limit 0/-N、--iterations 负值与空用例集在进入设备前拒绝（argparse 退出码 2），正数 limit 恰运行该数量用例（#784） | HostUT | tests/complex_solver/residual_test.py、测试自身 |
| tests/cholesky/ut/test_host_cholesky_ctest_loader_path.py | cholesky 五个 NPU CTest 的 ENVIRONMENT 以「构建库目录」开头的 LD_LIBRARY_PATH（主库不带 RUNPATH 且依赖同目录的 libcholesky_simt.so，缺少时 ctest 直接报加载失败）；调用方未设置 LD_LIBRARY_PATH 时不留尾随空项（cmake 脚本模式探针执行被测代码块）；并在 Host 编译非 950 的 Cholesky ARCH_MISMATCH 桩与本目录 ABI 测试源码，守护十四个入口的状态码与输出不变 | HostUT | src/cholesky/cholesky_unsupported.cpp、tests/cholesky/unsupported_test.cpp、tests/cholesky/CMakeLists.txt、测试自身 |
| tests/cpotrs/ut/test_host_cpotrs_entry_guards.py | Cpotrs 三角求解入口的入参、空问题和未绑定流校验 | HostUT | src/cpotrs/arch35/cpotrs.cpp、src/utils/aclsolver_scratch.cpp、测试自身 |
| tests/cgeqrf/ut/test_host_cgeqrf_readme_run_behavior.py | complex_qr 四件套 README 与 --run 路由的一致性守卫：README 须写明声明式套件（st/cases.json + 对应判据）与包运行器说明；run_tests.sh 转交 complex_qr/run_package.sh；build.sh 与 smoke_suite.sh 的声明分支均保留 cgeqrf/cungqr/cunmqr/ccgels 的 run_tests.sh 二次执行 | HostUT | build.sh、scripts/ci/smoke_suite.sh、tests/cgeqrf/README.md、tests/cungqr/README.md、tests/cunmqr/README.md、tests/ccgels/README.md、四件套 run_tests.sh 与 st 声明、测试自身 |
| tests/xlarft/ut/test_host_xlarft_test_sync.py | xlarft_test 参数校验段在合法调用后同步 handle 绑定的 stream（原先同步 nullptr 流，等不到已下发的内核），且 RunBadParams / main 逐层传入该 stream | HostUT | tests/xlarft/xlarft_test.cpp、测试自身 |
| tests/xlarft/ut/test_host_qr_mix_pipe_sync.py | QR MIX 共享内核流水线同步回归：验证 XlarftMaterializeV、MaterializeVBlock、BuildMinusTBlock 与 BuildTRowParallel(StreamG) 的 MTE2_S / V_S / V_MTE3 / S_MTE2 同步与数值正确性，并防止空闲核无效 StreamG DMA 搬运（逐字抽取并直接包含生产头文件在 Host 编译执行，需 g++，环境缺失自动 skip） | HostUT | src/xlarft/kernel/xlarft_mix.hpp、src/sgeqrf/kernel/mix_common.hpp、src/sgeqrf/kernel/t_rowparallel.hpp、测试自身 |

| tests/cholesky/ut/test_host_spotrs_batched_empty_info_guard.py | aclsolverSpotrsBatched 空矩阵分支在 count > 0 时写 info[0] 前校验设备范围，count == 0 时不写 info | HostUT | src/cholesky/arch35/cholesky_host.cpp、测试自身 |
| tests/cholesky/ut/test_host_cholesky_divide_by_diagonal.py | cholesky SIMT/Vector DivideByDiagonal 次正规分母与分子同步预缩放，避免 FTZ 清零且不修改调用方 diag | HostUT | src/cholesky/arch35/cholesky_simt.cpp、src/cholesky/arch35/cholesky_vector.cpp、测试自身 |
| tests/complex_qr/ut/test_host_complex_qr_buffer_guard.py | ComplexQrQueryBytes / ComplexQrQuery 复用 QRHostOutput 拒绝 Device 侧 lwork 输出指针，避免 Host 解引用崩溃 | HostUT | src/utils/complex_qr/arch35/complex_qr_host.cpp、src/utils/host_common.h、测试自身 |
| tests/complex_qr/ut/test_host_complex_qr_query_nullptr.py | 复数 QR 四接口 _bufferSize 查询入口（真实 TU：cgeqrf/cungqr/ccgels）数据缓冲传 nullptr 返回 SUCCESS 且与非空查询同值、标量校验保持；执行入口 nullptr/别名维持拒绝（#1301） | HostUT | src/cgeqrf/arch35/cgeqrf_host.cpp、src/cungqr/arch35/cungqr_host.cpp、src/cunmqr/arch35/cunmqr_host.cpp、src/ccgels/arch35/ccgels_host.cpp、src/utils/complex_qr/complex_qr_host.h、共享 ACL 桩（complex_qr_stubs.py）、测试自身 |

| tests/cpotrs/ut/test_host_cpotrs_null_handle_order.py | aclsolverCpotrs / aclsolverCpotrsBatched 先校验 handle 非空并返回 NOT_INITIALIZED，避免误先触发 Host info 的 DeviceSpan 报错 | HostUT | src/cpotrs/arch35/cpotrs.cpp、src/cpotrs_batched/arch35/cpotrs_batched.cpp、测试自身 |
| tests/cpotrs/ut/test_host_cpotrs_divide_pair.py | cpotrs Cholesky DividePair / DividePairComponent 防商与 PairSum 溢出、无穷对角元 NaN 及位偏置次正规预缩放（规避 DAZ/FTZ 冲零）Host 回归 | HostUT | src/utils/cholesky/cholesky_update.h、测试自身 |
| tests/cgetrs/ut/test_host_cgetrs_diag_reciprocal_range.py | ComputeNegatedReciprocal / TrsmScaleDiagRow 极大/极小/零/NaN/Inf 对角元素复数倒数缩放精度与边界传播 Host 回归 | HostUT | src/cgetrs/kernel/trsm_column_ops.hpp、测试自身 |
| tests/sgetrs/ut/test_host_sgetrs_diag_scale.py | sgetrs TRSM ScaleTrsmDiagRow 对次正规对角元预缩放防倒数溢出并显式处理零/单位/NaN 对角元 Host 回归 | HostUT | src/sgetrs/kernel/trsm_diag_scale.hpp、trsm_custom.hpp、trsm_upper_custom.hpp、测试自身 |
| tests/cgeqrf/ut/test_host_cgeqrf_host_guards.py | A2/A3 aclsolverCgeqrf 拒绝 Device 指针（HasDeviceBuffer）及 H2D/D2H aclrtMemcpy2dAsync 失败同步滞留防 UAF 回归（需 Host g++，环境缺失自动 skip） | HostUT | src/cgeqrf/cgeqrf_host.cpp、测试自身 |
| tests/cgeqrf/ut/test_host_cgeqrf_split_merge_large_m.py | cgeqrf 的 RunSplitComplex / RunMergeRealImag 按 4096 行分条切分并防护 DataCopy/DataCopyExtParams 16 位步长截断（逐字抽取生产代码编译验证） | HostUT | src/cgeqrf/cgeqrf_kernel.cpp、src/cgeqrf/kernel/pad.hpp、测试自身 |
| tests/cholesky/ut/test_host_cpotrf_batched_empty_n.py | aclsolverCpotrfBatched 在 n == 0, batch > 0 时按契约允许 Aarray == nullptr 且保留未绑定流拒接语义 | HostUT | src/cpotrf_batched/arch35/cpotrf_batched.cpp、测试自身 |
| tests/sgetrf/ut/test_host_sgetrf_blocked_factor_overflow.py | BlockedFactorLegacy / BlockedFactor 先将 m 宽化为 int64_t 再 +7 防 32 位有符号溢出 UB 回归 | HostUT | src/utils/real_lu_runtime.h、测试自身 |
| tests/common/test_host_mix_ksplit_consistency.py | MIX 家族分 K 上限的五处定义点一致性守卫：全 src 扫描后定义点集合必须恰为五处既有文件，符号名与正值校验，且每个 host 侧上限不低于 kernel 侧上限；副本漂移（多第 6 处、丢定义或 host 侧上限小于 kernel 侧）即红。纯文本解析零编译依赖，由 CI 全量 pytest 收集运行（#1526） | HostUT | src/sgeqrf/kernel/mix_common.hpp、src/sgels/arch35/sgels_host.cpp、src/sorgqr/arch35/sorgqr_host.cpp、src/sormqr/arch35/sormqr_host.cpp、src/xlarft/arch35/xlarft_host.cpp、测试自身 |
| tests/xlarft/ut/test_host_xlarft_cli_mode.py | xlarft_test 在初始化 ACL 前先校验 CLI 模式与参数个数，拒绝非法模式/多余参数（#1553） | HostUT | tests/xlarft/xlarft_test.cpp、测试自身 |
| tests/xsytrs/ut/test_host_xsytrs.py | Xsytrs 求解和工作区查询的 C 接口、主元、工作区、错误码与双精度结果 | HostUT | include/cann_ops_solver*.h, src/xsytrs, src/utils/bunch_kaufman, tests/xsytrs/ut, tests/common/bunch_kaufman |
| tests/xtrtri/ut/test_host_xtrtri.py | Xtrtri 两个接口的 C 签名和非 950 架构返回值、四种数据类型的工作区字节数、64 位尺寸检查、缓冲区重叠和下发失败 | HostUT | include、src/xtrtri、src/utils/complex_solver_host.h、tests/utils/lu_acl_stub.h、测试自身 |
| tests/sormqr/ut/test_host_sormqr_cli_mode.py | sormqr_test 在初始化 ACL 前严格校验模式与参数个数，拒绝缺少清单或多余参数调用（#1554） | HostUT | tests/sormqr/sormqr_test.cpp、测试自身 |
| tests/sorgqr/ut/test_host_sorgqr_cli_mode.py | sorgqr_test 命令行模式与 sweep/perfsweep 参数个数守卫（#1555）：未知模式、空模式与超额位置参数在 InitAcl 前以退出码 2 拒绝；无参默认流程、--files、sweep（<=5 参）与 perfsweep（<=4 参）正常分发（逐字抽取 main 编译执行，需 Host g++，缺失自动 skip） | HostUT | tests/sorgqr/sorgqr_test.cpp、测试自身 |
| tests/sorgtr/ut/test_host_sorgtr.py | Sorgtr 的 C 接口签名、工作区、流、参数校验与反射子顺序 | HostUT | include/cann_ops_solver*.h, src/sorgtr, src/utils/form_q, tests/sorgtr/ut |
| tests/cpotrf/ut/test_host_cpotrf_cli_validation.py | cpotrf_test 命令行参数个数与范围守卫（#1556）：保留 perf 性能模式同时拒绝多余位置参数、负数 deviceId、非正数 N 与非法整数并提前退出；合法 [deviceId, N] 在完整输入下正常完成正反上下三角分解并退出 0（模块级编译一次 cpotrf 桩程序，需 Host g++，缺失自动 skip） | HostUT | tests/cpotrf/cpotrf_test.cpp、tests/common/cli_test_program.py、tests/common/cli_acl_stub.h、测试自身 |

| tests/common/complex_qr/test_host_complex_qr_dma_stride.py | ComplexQrTransfer::Read/Write 超出 16 位 DataCopyExtParams stride 或 blockCount 时降级逐块搬运防回绕回归 | HostUT | src/utils/complex_qr/arch35/complex_qr_transfer.h、测试自身 |
| tests/common/complex_qr/test_host_complex_qr_divide_range.py | ComplexQr::Divide 独立双端 2 的幂预缩放 Smith 除法（#1516）：对分子与分母分别执行无舍入误差的 2 的幂缩放到正常区间后再除，防止大分子小分母溢出并保持不等次正规分母精度（在 Host 编译头文件验证，需 g++，缺失自动 skip） | HostUT | src/utils/complex_qr/arch35/complex_qr_device_helpers.h、测试自身 |
| tests/common/complex_qr/test_host_complex_qr_pitch_guard.py | ComplexQrTransfer 加固（#1679）：退化 gmPitch/ubPitch 不再回绕无符号步长计算并退化为逐块 DataCopyPad 且数据完整，合法 pitch 保持 strided 快路径，Sync 配对 AllocEventID/ReleaseEventID（在 Host 编译头文件验证，需 g++，缺失自动 skip） | HostUT | src/utils/complex_qr/arch35/complex_qr_transfer.h、src/cungqr/arch35/cungqr_kernel.cpp、测试自身 |
| tests/ccgels/ut/test_host_ccgels_solve_panel_divide.py | ccgels SolvePanel 复数除法 Smith 预缩放（#1547）：对分子与分母分别按 2 的幂（0.25 / 2^64）独立预缩放，防止大分子小分母溢出为 Inf 并避免不等次正规分母精度退化（逐字抽取 PrescaleComplexPair 与 DividePanelEntry 在 Host 编译执行，需 g++，缺失自动 skip） | HostUT | src/ccgels/arch35/ccgels_kernel.cpp、测试自身 |
| tests/sgels/ut/test_host_sgels_xlarft_empty_stream_guard.py | aclsolverSSgels / aclsolverXlarft 在空问题早退前强制校验已绑定流与 ResolveEntryStream 返回值回归 | HostUT | src/sgels/arch35/sgels_host.cpp、src/xlarft/arch35/xlarft_host.cpp、测试自身 |
| tests/common/test_host_getrs_handle_order.py | aclsolverSgetrs/aclsolverCgetrs 在 CheckArgs 与 ValidatePivots 前先校验 handle 与 stream（#1548） | HostUT | src/sgetrs/sgetrs_host.cpp、src/cgetrs/cgetrs_host.cpp、测试自身 |
| tests/spotrf/ut/test_host_spotrf_handle_stream_order.py | aclsolverSpotrf 在参数与 Device 指针查询前先校验 handle 与 stream（#1549） | HostUT | src/spotrf/spotrf_host.cpp、测试自身 |
| tests/spotrf/ut/test_host_spotrf_potrf_panel.py | LLCustom 面板 Cholesky 分解校验 p=0 零长 DataCopy、末列越界 MulAddDst、流水同步与事件释放回归（#1801） | HostUT | src/spotrf/kernel/potrf.hpp、测试自身 |
| tests/cgeqrf/ut/test_host_cgeqrf_handle_stream_order.py | aclsolverCgeqrf 在参数与 Device 指针查询前先校验 handle 与 stream（#1552） | HostUT | src/cgeqrf/cgeqrf_host.cpp、测试自身 |
| tests/utils/test_host_c64_kernel_reciprocal.py | c64 复数归一化倒数、极值预缩放、零/NaN/Inf 边界传播与选主元和向量同步守卫回归（#1653） | HostUT | src/utils/kernel/c64/complex_reciprocal.hpp、src/utils/kernel/c64/getf2.hpp、src/utils/kernel/c64/trsm_upper_custom.hpp、测试自身 |
| tests/cmatinv_batched/ut/test_host_cmatinv_batched_pivot.py | ComplexBatchVector::NormalizePivot 极值主元 2 的幂次预缩放回归，保持 2 次向量除法并覆盖次正规与超大主元 IEEE/FTZ 精度（#1809） | HostUT | src/utils/complex_solver_batch_vector.hpp、测试自身 |

上表「PreSmoke 选择锚」列列出各测试判定对象涉及的仓库资产：这些路径的变更会经
`scripts/ci/select_ops.py` 触发对应算子（或全量）的 PreSmoke 设备冒烟，从而在 PR 阶段
回归算子功能与精度；Host 判定逻辑本身则由 HostUT 门禁全量运行。选择规则见
`docs/zh/ci_tests.md`。

## 运行方式

```bash
# 全量（注意剥离可能污染 numpy/libffi 的 Ascend LD_LIBRARY_PATH，见下）
# 只按 test_host_*.py 过滤会漏掉同样纯 Host、不按该命名约定的校验套件；
# 唯一需要设备环境的 pytest 套件是 tests/cholesky/test_runtime_failures.py，显式排除即可。
env -u LD_LIBRARY_PATH python3 -m pytest -q tests/ --ignore=tests/cholesky/test_runtime_failures.py

# 单文件
python3 -m pytest -q tests/common/test_host_build_path_arguments.py

# 单独验证 aclsolverDnIRSParamsSetTol
python3 -m pytest -q tests/irs_params_set_tol/ut/test_host_irs_params_set_tol.py

# CI 门禁入口（与 .gitcode/workflows/ut_action.yml 一致，含依赖安装与 makeself 准备）
bash scripts/ci/run_host_ut.sh
```

### IRS 参数接口单项测试

每个接口的测试文件可单独运行，覆盖 C11 签名、接口行为、ACL 上下文异常、SoC 异常和非 950 构建。Destroy 用例检查在 Context 或 SoC 查询异常时仍能释放对象，且不调用 ACL 运行时。Create 和 GetMaxIters 还覆盖输出指针属性查询失败、Device 地址和未注册的 Host 地址。每个接口单独编译为一个测试程序。Ascend 950 的 CTest 名称与接口名相同，其他构建在接口名后加 `_arch_mismatch`。

运行全部 9 个 IRS 参数接口的 Host UT 可使用 `python3 -m pytest -q tests/irs_params_*/ut/`。

| 接口 | Host UT | C++ 测试用例 |
| --- | --- | --- |
| [`aclsolverDnIRSParamsCreate`](../docs/zh/irs_params_create.md) | [`test_host_irs_params_create.py`](irs_params_create/ut/test_host_irs_params_create.py) | [`irs_params_create_test.cpp`](irs_params_create/irs_params_create_test.cpp) |
| [`aclsolverDnIRSParamsDestroy`](../docs/zh/irs_params_destroy.md) | [`test_host_irs_params_destroy.py`](irs_params_destroy/ut/test_host_irs_params_destroy.py) | [`irs_params_destroy_test.cpp`](irs_params_destroy/irs_params_destroy_test.cpp) |
| [`aclsolverDnIRSParamsSetSolverPrecisions`](../docs/zh/irs_params_set_solver_precisions.md) | [`test_host_irs_params_set_solver_precisions.py`](irs_params_set_solver_precisions/ut/test_host_irs_params_set_solver_precisions.py) | [`irs_params_set_solver_precisions_test.cpp`](irs_params_set_solver_precisions/irs_params_set_solver_precisions_test.cpp) |
| [`aclsolverDnIRSParamsSetRefinementSolver`](../docs/zh/irs_params_set_refinement_solver.md) | [`test_host_irs_params_set_refinement_solver.py`](irs_params_set_refinement_solver/ut/test_host_irs_params_set_refinement_solver.py) | [`irs_params_set_refinement_solver_test.cpp`](irs_params_set_refinement_solver/irs_params_set_refinement_solver_test.cpp) |
| [`aclsolverDnIRSParamsSetTol`](../docs/zh/irs_params_set_tol.md) | [`test_host_irs_params_set_tol.py`](irs_params_set_tol/ut/test_host_irs_params_set_tol.py) | [`irs_params_set_tol_test.cpp`](irs_params_set_tol/irs_params_set_tol_test.cpp) |
| [`aclsolverDnIRSParamsSetTolInner`](../docs/zh/irs_params_set_tol_inner.md) | [`test_host_irs_params_set_tol_inner.py`](irs_params_set_tol_inner/ut/test_host_irs_params_set_tol_inner.py) | [`irs_params_set_tol_inner_test.cpp`](irs_params_set_tol_inner/irs_params_set_tol_inner_test.cpp) |
| [`aclsolverDnIRSParamsSetMaxIters`](../docs/zh/irs_params_set_max_iters.md) | [`test_host_irs_params_set_max_iters.py`](irs_params_set_max_iters/ut/test_host_irs_params_set_max_iters.py) | [`irs_params_set_max_iters_test.cpp`](irs_params_set_max_iters/irs_params_set_max_iters_test.cpp) |
| [`aclsolverDnIRSParamsSetMaxItersInner`](../docs/zh/irs_params_set_max_iters_inner.md) | [`test_host_irs_params_set_max_iters_inner.py`](irs_params_set_max_iters_inner/ut/test_host_irs_params_set_max_iters_inner.py) | [`irs_params_set_max_iters_inner_test.cpp`](irs_params_set_max_iters_inner/irs_params_set_max_iters_inner_test.cpp) |
| [`aclsolverDnIRSParamsGetMaxIters`](../docs/zh/irs_params_get_max_iters.md) | [`test_host_irs_params_get_max_iters.py`](irs_params_get_max_iters/ut/test_host_irs_params_get_max_iters.py) | [`irs_params_get_max_iters_test.cpp`](irs_params_get_max_iters/irs_params_get_max_iters_test.cpp) |

## 环境前置

运行全量前，将 `ASCEND_HOME_PATH` 设为本机 CANN Toolkit 安装目录，供测试中的 `build.sh` 环境检查使用。

Host 回归使用 CPU 执行，但以下依赖项仅部分用例需要。未显式设置环境变量时，测试会自动探测本机 CANN 与 `PATH`；探测不到则以 `skip` 结束，不会把环境缺失误报为功能失败。显式设置但路径无效时仍会失败，并提示缺少的文件。使用 `-fsanitize=undefined` 的测试（复数除法/主元值域、SGELS 精度裁决）需要能够链接 UBSan 的 C++17 工具链；缺少编译器或 UBSan 运行库（链接报 `cannot find -lubsan`）时自动 skip，补装与编译器版本匹配的 UBSan 运行库后即可执行。

| 依赖 | 使用方 | 显式配置 | 自动探测 |
|---|---|---|---|
| `acl/acl.h` | `test_host_complex_divide_range.py`、`test_host_complex_pivot_range.py` 使用真实 ACL ABI 类型编译 Host 回归 | `ACL_INCLUDE_PATH` 指向包含 `acl/acl.h` 的目录 | `ASCEND_HOME_PATH` / `ASCEND_TOOLKIT_HOME` 下的 `aarch64-linux/include`、`x86_64-linux/include`、`include`、`runtime/include`、`runtime/include/external`，以及 `/usr/local/Ascend/ascend-toolkit/latest`、`~/Ascend/ascend-toolkit/latest` 和 `cann-*` 版本目录 |
| makeself 2.5.x | `test_host_cpack_run_registration.py` 通过仓库 `cmake/makeself.cmake` 生成 `.run` | `SOLVER_MAKESELF_PATH` 指向包含 `makeself.sh` 的目录 | 仓库 `build/third_party/makeself`，以及 CANN 自带的 `.../tikcpp/ascendc_kernel_cmake/fwk_modules/util/makeself`、`.../op_project_tmpl/cmake/util/makeself` |
| 系统 LAPACK 与 g++ | `test_host_framework_lapack.py` 编译并运行 C++ 一致性测试基础库的主机自检 | 无 | `g++` 与 `-llapack -lblas` 的链接探测，缺失时 skip；CI 的 HostUT 在运行前安装 `libblas-dev`、`liblapack-dev` |

```bash
# 以本机 CANN 为例，路径按实际安装替换
export ACL_INCLUDE_PATH=/usr/local/Ascend/ascend-toolkit/latest/aarch64-linux/include
export SOLVER_MAKESELF_PATH=/usr/local/Ascend/ascend-toolkit/latest/aarch64-linux/tikcpp/ascendc_kernel_cmake/fwk_modules/util/makeself
```

`cmake` / `cpack` 优先使用 `requirements.txt` 安装的 `cmake` 包，缺失时回退到 `PATH` 中同一目录下的二进制。CI 的 HostUT 在运行前经 `scripts/ci/prepare_makeself.sh` 准备固定版本的 makeself（URL/SHA256 与 `cmake/third_party/makeself-fetch.cmake` 一致，由 `test_host_pre_commit_hooks.py` 守卫对齐）并自动设置 `SOLVER_MAKESELF_PATH`，因此 CI 门禁不依赖本机 CANN；本地未配置且无 CANN 时该用例自动 skip。

## 新增测试的指引

1. **登记本清单**：新增 `test_host_*.py` 后在本表登记一行（测试文件、覆盖面、运行门禁 `HostUT`、PreSmoke 选择锚），`test_host_pre_commit_hooks.py` 会校验登记完整性；
2. **无需挂接 pre-commit**：HostUT 全量收集 `tests/`，注册表维护成本为零；`.pre-commit-config.yaml` 仅保留代码格式、拼写与开源合规钩子，测试钩子回流会被 `test_host_pre_commit_hooks.py` 拦截（#1545）；
3. **环境自备**：外部二进制依赖（如 cpack 测试的 makeself）优先复用 `toolkit_roots` 探测或 `scripts/ci/prepare_makeself.sh` 供给，环境缺失自动 skip，不把环境缺失误报为功能失败；
4. **设备依赖测试**：torch_npu / NPU Runtime 类测试只经 `run_tests.sh` / 声明式框架门控，不进 HostUT 全量命令；
5. **PreSmoke 选择锚**：`src/<op>/`、`tests/<op>/` 改动定向触发对应算子冒烟，`tests/common/`、`tests/utils/`、`src/utils/`、共享头与构建系统改动回退全量，规则与自检样例见 `docs/zh/ci_tests.md`。

## 相关文档

- 门禁分工与 CI 入口（HostUT 全量 / PreSmoke 增量）：`docs/zh/ci_tests.md`；
- 历史钩子挂接动机（已于 #1545 精简）：见各合入 PR（#273/#435/#440/#446/#449/#450 等）；
- `tests/` 下设备测试与 CLI 脚本的运行：各目录 README 与 `build.sh --run`。
- 声明式冒烟用例框架（cases.json + golden.py，公共生成/执行/比对）：`tests/common/solver_smoke/README.md`。
- [C++ 一致性测试基础库](common/framework/framework.cmake)提供 LAPACK 参考实现、残差检查和设备环境封装。用例写法见 [LU 分解](utils/getrf_lapack_test.h)和[对称特征值分解](../src/syevj/README.md#测试用例)，求解结果残差检查的用法见 `tests/ccgesv/ccgesv_lapack_test.cpp`。

## conftest.py（共享 fixture）

`tests/conftest.py` 提供 Host 测试的共享 pytest fixture：

| fixture | 功能 | 使用方 |
|---|---|---|
| `acl_include` | 探测并校验 ACL 头文件目录 | 复数求解和 Cholesky Host 测试 |
| `ubsan_toolchain` | 探测可链接 UBSan 的 C++ 编译器 | 复数值域和 SGELS 精度裁决测试 |
| `toolkit_roots` | 自动探测 ACL 头文件与 makeself 位置（环境变量优先，无则 fallback 到常用安装路径） | test_host_cpack_run_registration.py 等 |

新增需要探测外部工具路径的 Host 测试时优先复用 `toolkit_roots`，不要在各测试文件内重复探测逻辑。
