# tests/utils —— 共享测试工具

Host 侧共享 Python/C++ 工具，被各算子测试的 `data/gen_data.py` 与 `data/verify_result.py` 消费。

## Python 工具

| 文件 | 核心接口 | 消费方 |
|---|---|---|
| verify_utils.py | `read_binary_strict(path, dtype, expected_count=None)`——字节对齐 + 元素数双重校验 | sgetrf/cgetrf/sgetrs/cgetrs/cgetri_batched/cmatinv_batched/cheevj/cgeqrf/cholesky/spotrf/cpotrf（直接导入）；sgetri/cgetri 经 `run_verification` 间接使用 |
| verify_utils.py | `verify_inverse(input, inv, order, dtype, mismatch)`——A·A⁻¹ ≈ I 判定 | sgetri/cgetri |
| verify_utils.py | `run_verification(input, inv, dtype, mismatch)`——CLI 入口：argv 阶数（缺省 32）、调用 verify_inverse、退出码 0/1 | sgetri/cgetri |
| lu_verify_utils.py | `solve_lu/forward_substitution/backward_substitution`——LU 参考解计算（#612 向量化） | sgetrs/cgetrs |
| lu_verify_utils.py | `solve_lu(..., trans=)/forward_substitution_transposed/backward_substitution_transposed/inverse_permutation`——trans 多档转置链参考解（#637） | sgetrs/cgetrs |
| lu_verify_utils.py | `verify_trans_cases/trans_output_name`——多 trans 档系统级比对驱动，缺失档自动跳过（#637） | sgetrs/cgetrs |
| lu_verify_utils.py | `load_pivots(path, n)`——1-based 主元校验+转换 | sgetrs/cgetrs |
| lu_verify_utils.py | `compare_and_report(x_ref, x, n, nrhs)`——eps 双条件整体比对（比对前提升到 float64，避免有限复数分量幅值溢出，#528） | sgetrs/cgetrs |
| lu_verify_utils.py | `resolve_data_dir(sub_dir, caller_file)`——数据目录双布局解析：仓根 cwd 布局优先，否则回退脚本所在 data 目录 | sgetrs/cgetrs |
| lu_verify_utils.py | `contract_warning(n, nrhs, limit, doc)`——超出文档契约规模时提示（不中断） | sgetrs/cgetrs |
| lu_verify_utils.py | `l1norm(a)`——列绝对值和的最大值，作参考解误差分母 | sgetrs/cgetrs（经 `verify_trans_cases` → `compare_and_report` 间接使用） |
| lu_verify_utils.py | `run_cli(main_fn)`——CLI 退出码语义（True→0 / False 或异常→1） | sgetrf/cgetrf/sgetrs/cgetrs |
| getrf_verify_utils.py | `error_ratio`——相对误差（参考为 0 时退化为绝对误差，#703）；`report_mismatches`——失配统计与明细输出（j 外层 i 内层顺序、32 条限流）；`format_complex_parts` / `format_real`——cgetrf 与 sgetrf 两族日志格式 | cgetrf/sgetrf |
| batched_inverse_fixture.py | `gen_batched_inverse_inputs(case)`/`gen_real_batched_inverse_inputs(case)`——批量求逆共享夹具：复数孪生在 seed 42 下复现存量 `data/gen_data.py` 构造（逐行把对角元抬到其余元素模之和以上，复数对角占优；RNG 消耗次序与旧脚本一致，设备消费字节与迁移前相同）；实数孪生取同族口径（与 `tests/sgetri/st/golden.py` 构造规则一致） | cgetri_batched/cmatinv_batched/sgetri_batched/smatinv_batched 的 `st/golden.py` |

## C++ 工具

| 文件 | 功能 | 消费方 |
|---|---|---|
| test_utils.h | ReadFile/WriteFile 设备文件 IO | cgeqrf/cgetrs/sgetrs 等 `<op>_test.cpp` |
| test_utils.h | `RunGetrsTransSweep`——getrs 系多 trans 档扫描驱动：恢复 B、调算子、按档落盘（#637） | sgetrs/cgetrs `<op>_test.cpp` |
| qr_test_utils.h | QR 测试共用断言 | sgels、sgeqrf、sorgqr、sormqr、xlarft |
| qr_file_case.h | 实数 QR 族（sgeqrf/sorgqr/sormqr）声明式冒烟套件的文件模式辅助：行主序↔列主序互转与行主序原样读写的公共件；设备调用序列（bufferSize 查询、devInfo 硬校验、输出非有限拒绝）保留在各 `*_test.cpp` 调用方 | sgeqrf/sorgqr/sormqr 的 `*_test.cpp`（`--files` 模式） |
| cholesky/fixture_runner.cpp | Cholesky 五接口共享调用与设备管理 | cholesky/cpotrf_950 等 |
| complex_solver_test.h | `Session`（ACL 初始化/设备/流/句柄与逆序释放）、`RunSingle`/`RunBatched`（读取→上传→指针数组→调用→同步→CheckInfo→落盘）：复数 LU 族测试的共享 ACL 资源管理与调用链 | cgetrf/cgetri/cgetri_batched/cmatinv_batched 的 `<op>_test.cpp`（薄封装）、tests/complex_solver |
| getrf_lapack_test.h | getrf 与 LAPACK `xGETRF` 的一致性用例（GoogleTest 参数化）：主机侧 LAPACK 参考分解、设备侧 `info` 对比、主元范围与归一化残差检查；数据与参考结果运行时生成，不需要数据脚本。依赖 C++ 一致性测试基础库 `tests/common/framework` | `sgetrf_lapack_test.cpp`、`cgetrf_lapack_test.cpp` |
| acl_runtime_guard.h | `AclRuntimeGuard`——设备测试入口共用的 ACL/solver 资源 RAII 守卫：构造后按创建顺序置 initialized/deviceSet 并填入 handle/stream，析构按 handle → stream → device → finalize 逆序释放；提前返回与异常抛出走同一析构路径 | cheevj/spotrf 的 `<op>_test.cpp`、complex_qr/profile_case.cpp |
| lu_acl_stub.h | LU 族 Host 入口守卫的最小 ACL 接口桩（PointerGetAttributes/GetDevice/MemGetAddressRange/带容量校验的 MemcpyAsync/MallocHost 等），让 host TU 在无设备库时编译并演练入口校验 | cgetrf/cgetri/complex_solver 的 entry_guards Host 回归 |

## sys.path 约定

消费方（`tests/<op>/data/*.py`）通过 `sys.path.insert` 注入 `tests/utils` 目录后 `from verify_utils import ...`。新建 verify 脚本请遵循同款注入（参照 `tests/sgetrf/data/verify_result.py` 文件头的 `sys.path.insert` 块；不固定引用行号，避免随编辑漂移）。

## 日志流约定

`verify_utils.py` 不在导入期执行任何 `logging.basicConfig`（#662）。模块级日志配置是导入副作用：`basicConfig` 在 root logger 已有 handler 时为 no-op，会静默吞掉后配置消费方的 `stream` 声明——cpotrf 的 13 个 Host 用例红与 #661 的 cholesky/cheevj 输出流偏移均由此而来。每个 `verify_result.py` 须在文件头自行声明输出流，与导入顺序无关：

- 需要 stdout 的脚本：`logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)`；
- 沿用 stderr 的脚本：`logging.basicConfig(level=logging.INFO, format="%(message)s")`。

两者都不声明时，logging 输出走 lastResort 处理器（仅 WARNING 以上），INFO 级的 `[Success]`/`[Failed]` 结论会被吞掉。

## verify_utils 的 expected_count

`read_binary_strict` 的 `expected_count` 参数（issue #598）：传入期望元素数后，截断/追加文件在读取点报精确差异（`expected N elements, got M`）——主要 verify 脚本已接入（sgetrf/cgetrf/sgetri/cgetri/cgetri_batched/cmatinv_batched/cheevj/cgeqrf/cholesky/spotrf/cpotrf 及 fixtures），部分直接调用 `read_binary_strict` 的新脚本仍可省略该参数（向后兼容，默认不校验）。
