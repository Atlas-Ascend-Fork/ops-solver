# ops-solver CI 冒烟与 UT

PR 流水线的 Test 阶段并行执行 Host UT 和 NPU 冒烟。下文的超时从各脚本启动受限命令时开始计时。依赖准备、变更清单下载和日志归档等步骤还会增加流水线耗时。

## 门禁分工

检查分三层：`.pre-commit-config.yaml` 仅保留代码格式、拼写与开源合规等提交质量钩子（#1545）；Host 测试回归由本阶段 HostUT 门禁全量运行；算子功能与精度回归由 PreSmoke 门禁按 PR 变更清单增量运行。原挂接在 pre-commit 的 Host 测试钩子已随 #1545 精简，相关测试一律经 HostUT/PreSmoke 执行，不得回流 pre-commit（由 `tests/common/test_host_pre_commit_hooks.py` 守卫）。

## Host UT

- workflow：`.gitcode/workflows/ut_action.yml`。
- 入口：`bash scripts/ci/run_host_ut.sh --skip-install`；本地省略 `--skip-install` 会安装 `requirements.txt`。
- 范围：全量 `tests/` 主机回归（显式排除依赖 `torch_npu` 的 `tests/cholesky/test_runtime_failures.py`，同时覆盖非 `test_host_*.py` 命名的纯 Host 校验套件），不需要 NPU。pytest 收集和执行共用 2340 秒超时，依赖安装和 makeself 准备在计时开始前完成；脚本默认与 workflow 注入一致，可用 `UT_TIMEOUT_SECONDS` 调整。
- CPack 用例使用经 SHA256 校验的固定版本 makeself，缓存由 `scripts/ci/prepare_makeself.sh` 准备；本地有 CANN 时也可自动使用其 makeself。
- `LD_LIBRARY_PATH` 仅在 Host pytest 进程内清除，避免 Ascend 库干扰 numpy/libffi。

## PR 增量冒烟

- workflow：`.gitcode/workflows/smoke_action.yml`。
- 入口：`bash scripts/ci/run_smoke.sh pr_filelist.txt`。变更清单由 PreBuild 上传 OBS，再由本 workflow 显式下载；清单为空或缺失时 CI 失败，不会假通过。
- `scripts/ci/select_ops.py` 从变更路径选择算子：
  - 算子目录由 `tests/<op>/CMakeLists.txt` 自动发现，不维护全局算子清单；`src/<op>/`、`tests/<op>/` 变更选择对应算子。新增普通算子只需按目录约定提供源码和测试，无需修改 CI 选择脚本。
  - 跨算子共享头文件通过仓库 `#include` 关系图自动找出包含它的算子测试（解析相对路径及仓库根、`src/`、`tests/`、`include/`、`src/utils/`、`tests/utils/`、`tests/common/` 等搜索根），无需在脚本中维护头文件消费者表；例如复杂 QR、实数 QR MIX、GESVDJ/双对角约化以及 `tests/sgetrf/` 的共享测试头。
  - 无法从头文件包含关系推导的共享实现依赖，直接读取 `src/CMakeLists.txt` 中的 `deps_*` / `test_deps_*` 构建依赖声明，不再维护单独的算子配置文件：脚本按测试算子的依赖闭包反向找出受影响的测试；例如修改 `src/sgeqrf/` 会选择 `sgels`、`sormqr`，修改 `src/cgetrf/` 会选择依赖它的测试。依赖声明中引用了无法解析的 CMake 变量时按配置错误失败。
  - 公共头、`src/utils`、公共测试工具、构建系统：测试所有可发现的算子，运行仍受总超时约束。
  - `run_smoke.sh --compile-only`（`select_ops.py --changed-only`）只选择直接位于 `src/<op>/`、`tests/<op>/` 的变更算子用于编译门禁；该模式不展开共享头/构建依赖消费者、不读取公共路径全量规则，未知算子目录仍按配置错误失败。
  - CI/workflow/CI 脚本自身变更：选择下述 Spotrf 自检套件。
  - 仅文档等无设备影响的变更：明确跳过设备冒烟。
  - 未知的 `src/<op>/` 或 `tests/<op>/` 目录没有对应 `tests/<op>/CMakeLists.txt` 且没有构建依赖消费者时按配置错误失败；其他未被规则识别的非文档路径回退全算子（fail-closed）；选中算子为空时仅 `reason=none` 允许退出 0，其余原因按配置错误失败。
- 不支持当前架构的测试在两个层面声明，不维护容易过时的芯片名单：编译期由 `tests/<op>/CMakeLists.txt` 的 `SOLVER_TEST_ARCH` 门控跳过构建（根 `CMakeLists.txt` 将 `--soc` 映射为 arch35（ascend950*）/arch22（ascend910*）/arch20（ascend310p*））；执行期已迁入声明式框架的算子由 `tests/<op>/st/cases.json` 的 `requires_arch` 门控（runner 把 `--soc` 映射为同一标签）。缺二进制时仅当门控消息存在于构建日志且构建树中没有该算子的测试目标才允许跳过；无条件打印门控类告警但正常生成测试目标的算子（如 ccgels/cungqr/cunmqr），缺二进制一律按构建失败处理。
- 与 `build.sh --run` 一致：Real LU/QR 独立套件运行自带小规模功能与边界用例，Sgetrf 还执行次正规数回归；其他缺少数据脚本的套件只做编译检查并明确跳过执行。
- 使用 C++ 一致性测试基础库（`tests/common/framework`）的测试程序随所属算子一起选中，例如 `sgetrf`、`cgetrf` 的 LAPACK 对比测试。CMake 配置时把它们登记到构建目录的 `solver_test_framework_targets.txt`，`build.sh --run` 和冒烟脚本据此逐个运行，退出码 0 即通过；它们自带校验，不需要数据脚本，也不需要在脚本中登记。算子的主测试 `<op>_test` 本身就是这类测试时，只运行它，不再走数据脚本流程。
- 一次构建后逐个运行算子。总预算 2340 秒、单算子执行预算 240 秒，另有 30 秒强制退出宽限；脚本默认与 workflow 注入一致，两个值分别可用 `SMOKE_TIMEOUT_SECONDS` 和 `SMOKE_TEST_TIMEOUT_SECONDS` 调整。总预算从启动 smoke_suite.sh 时开始，覆盖构建和所选测试的执行。文件清单下载、算子选择和后续日志归档均在计时范围之外。

## 性能回归（可选，手动触发）

- 入口：`bash scripts/ci/run_perf.sh [op ...]`（需性能验收环境）；默认执行 `sgeqrf xlarft sorgqr sormqr sgels cheevj` 的性能模式，`PERF_OPS`/参数可覆盖。
- 覆盖：sgeqrf（`perfsweep <cases>`）、xlarft（`perf`）、sorgqr/sormqr/sgels（`perfsweep`）、cheevj（`cheevj_benchmark`）。cholesky 的 native benchmark 需配置文件，按 `tests/cholesky/README.md` 手工执行。
- 未接入 PR 流水线：性能数据不作为 PR 门禁（见 issue #1399），结果只归档；本流程是后续建立基线阈值的前提。
- `.gitcode/workflows` 由 CI 工程维护；性能环境与镜像就绪后，可由 CI 工程维护者新增手动触发的 workflow 调用上述入口（issue #1399）。

本地示例：

```bash
# 全量 Host UT（指定 conda 环境后）
bash scripts/ci/run_host_ut.sh --skip-install

# 按 PR 文件清单选择算子
bash scripts/ci/run_smoke.sh pr_filelist.txt

# 在 arch22 真机上执行 Spotrf 的全部冒烟用例
SOC_VERSION=ascend910b DEVICE_ID=0 bash scripts/ci/run_smoke.sh spotrf

# 全量算子冒烟，不等于官方全量性能/精度验收
bash scripts/ci/run_smoke.sh all

# 不访问 NPU 的 CI 选择器、超时和小规模链路样例
python3 -m pytest -q tests/common/test_host_ci_smoke.py
```

Spotrf 自检样例复用仓库既有声明套件（`tests/spotrf/st/cases.json` + `st/golden.py`）与测试二进制，经 `tests/common/solver_smoke/runner.py` 生成数据、执行并判定，覆盖真实 CANN 编译、NPU Cholesky 执行和 Cholesky 重构残差精度校验（arch22 门控），不将性能回归混入 PR 冒烟。

上面的 `run_smoke.sh spotrf` 选择的是算子，而非单个矩阵。当前 arch22 上执行 3 个用例：`spotrf_16_lower`、`spotrf_16_upper` 和 `spotrf_129_upper`。若只复跑 129 阶上三角用例，在完成上述构建后执行：

```bash
LD_LIBRARY_PATH="$PWD/build${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
    python3 tests/common/solver_smoke/runner.py --op spotrf --build build --soc ascend910b --device 0 --case spotrf_129_upper
```
