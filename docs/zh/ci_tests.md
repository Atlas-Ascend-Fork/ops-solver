# ops-solver CI 冒烟与 UT

PR 流水线的 Test 阶段并行执行 Host UT 和 NPU 冒烟。下文的超时从各脚本启动受限命令时开始计时。依赖准备、变更清单下载和日志归档等步骤还会增加流水线耗时。

## Host UT

- workflow：`.gitcode/workflows/ut_action.yml`。
- 入口：`bash scripts/ci/run_host_ut.sh --skip-install`；本地省略 `--skip-install` 会安装 `requirements.txt`。
- 范围：全量 `test/` 主机回归（显式排除依赖 `torch_npu` 的 `test/cholesky/test_runtime_failures.py`，同时覆盖非 `test_host_*.py` 命名的纯 Host 校验套件），不需要 NPU。pytest 收集和执行共用 2340 秒超时，依赖安装和 makeself 准备在计时开始前完成；脚本默认与 workflow 注入一致，可用 `UT_TIMEOUT_SECONDS` 调整。
- CPack 用例使用经 SHA256 校验的固定版本 makeself，缓存由 `scripts/ci/prepare_makeself.sh` 准备；本地有 CANN 时也可自动使用其 makeself。
- `LD_LIBRARY_PATH` 仅在 Host pytest 进程内清除，避免 Ascend 库干扰 numpy/libffi。

## PR 增量冒烟

- workflow：`.gitcode/workflows/smoke_action.yml`。
- 入口：`bash scripts/ci/run_smoke.sh pr_filelist.txt`。变更清单由 PreBuild 上传 OBS，再由本 workflow 显式下载；清单为空或缺失时 CI 失败，不会假通过。
- `scripts/ci/select_ops.py` 从变更路径选择算子：
  - `src/<op>/`、`test/<op>/`：除适用下述全量规则的公共目录外，按名称选择算子。若对应的 `test/<op>/CMakeLists.txt` 不存在，选择器报告配置错误。
  - 公共头、`src/utils`、公共测试工具、构建系统：测试所有可发现的算子，运行仍受总超时约束。
  - 复杂 QR 公共代码：展开到其关联算子测试。
  - 实数 QR 的 MIX 公共头 `src/sgeqrf/kernel/mix_common.hpp` 及其包含的三个同目录头文件会选择 `sgels`、`sgeqrf`、`sorgqr`、`sormqr`、`xlarft` 的冒烟测试。
  - CI/workflow/CI 脚本自身变更：运行下述 16×16 Spotrf 自检样例。
  - 仅文档等无设备影响的变更：明确跳过设备冒烟。
  - 其余无法映射到算子或专项规则的非文档路径触发全量冒烟；选中算子为空时仅 `reason=none` 允许退出 0，其余原因按配置错误失败，不产生假通过。
- 不支持当前芯片的测试由其 `test/<op>/CMakeLists.txt` 已有的 SoC 门控跳过，不维护容易过时的算子名单。缺二进制时仅当门控消息存在于构建日志且构建树中没有该算子的测试目标才允许跳过；无条件打印门控类告警但正常生成测试目标的算子（如 ccgels/cungqr/cunmqr），缺二进制一律按构建失败处理。
- 与 `build.sh --run` 一致：Real LU/QR 独立套件运行自带小规模功能与边界用例，Sgetrf 还执行次正规数回归；其他缺少数据脚本的套件只做编译检查并明确跳过执行。
- 一次构建后逐个运行算子。总预算 2340 秒、单算子执行预算 240 秒，另有 30 秒强制退出宽限；脚本默认与 workflow 注入一致，两个值分别可用 `SMOKE_TIMEOUT_SECONDS` 和 `SMOKE_TEST_TIMEOUT_SECONDS` 调整。总预算从启动 smoke_suite.sh 时开始，覆盖构建和所选测试的执行。文件清单下载、算子选择和后续日志归档均在计时范围之外。

本地示例：

```bash
# 全量 Host UT（指定 conda 环境后）
bash scripts/ci/run_host_ut.sh --skip-install

# 按 PR 文件清单选择算子
bash scripts/ci/run_smoke.sh pr_filelist.txt

# 显式执行 16x16 Cholesky 真机样例
SOC_VERSION=ascend910b DEVICE_ID=0 bash scripts/ci/run_smoke.sh spotrf

# 全量算子冒烟，不等于官方全量性能/精度验收
bash scripts/ci/run_smoke.sh all

# 不访问 NPU 的 CI 选择器、超时和小规模链路样例
python3 -m pytest -q test/common/test_host_ci_smoke.py
```

Spotrf 样例复用仓库既有 `gen_data.py`、测试二进制和 `verify_result.py`，显式传入 `--n 16`，覆盖真实 CANN 编译、NPU Cholesky 执行和 Cholesky 重构精度校验，不将性能回归混入 PR 冒烟。
