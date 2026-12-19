# cpotrs 样例（Ascend 950 C API）

## 算子描述

- 本样例驱动 [aclsolverCpotrs](../../docs/zh/cpotrs.md)（使用已有 Cholesky 因子求解 A·X = B，原地覆盖右端项），按 fixtures 清单逐用例完成因子与 RHS 装载、LOWER/UPPER 求解与逐位确定性检查。
- 输入须为 aclsolverCpotrf 输出的因子；矩阵为 COMPLEX64、Device 列主序；`n ∈ [0, 4096]`，`nrhs ∈ [0, 128]`，`lda/ldb >= max(1, n)`；`devInfo` 逐次写入。完整契约见 [cpotrs 接口说明](../../docs/zh/cpotrs.md)。

## 目录结构介绍

```text
cpotrs/
├── CMakeLists.txt  # 测试目标构建配置（按 SOLVER_TEST_ARCH=arch35 门控）
├── cpotrs_test.cpp # CholeskyTest::Run 薄入口（fixture_runner 驱动全部用例）
├── st/             # 声明式冒烟用例：cases.json（参数 + accuracy 声明）+ golden.py（fixtures 规格）
├── ut/             # Host 回归守卫（test_host_*.py）
└── assets/data/    # runner 生成的 fixtures 数据（manifest 与逐用例输入/golden）
```

## 编译运行

```bash
bash build.sh --ops=cpotrs --soc=ascend950 --run
```

运行流程：`build.sh --run`（或 `python3 tests/common/solver_smoke/runner.py --op cpotrs --build build --soc ascend950pr`）由 `st/cases.json` + `st/golden.py` 生成 fixtures 用例到 `assets/data/` → `cpotrs_test` 执行 NPU 调用与逐位确定性检查 → runner 按 `st/cases.json` 的 accuracy 声明（`strategy: residual`，LAPACK 后向残差口径，判定实现见 `tests/common/solver_smoke/compare.py`）校验。

- 完整数值/契约门禁与可配置维数、batch、RHS、padding 的通用测试见 [tests/cholesky](../cholesky/README.md)。
