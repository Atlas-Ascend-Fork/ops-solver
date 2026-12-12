# cpotrf_batched 样例（Ascend 950 C API）

## 算子描述

- 本样例驱动 [aclsolverCpotrfBatched](../../docs/zh/cpotrf_batched.md)（Device 指针数组逐矩阵 Cholesky 分解），按 fixtures 清单逐用例完成指针数组装载、LOWER/UPPER 分解与逐位确定性检查。
- 矩阵为 COMPLEX64、Device 列主序；`n ∈ [0, 4096]`，`batchSize ∈ [0, 1000000]`，`lda >= max(1, n)`；`infoArray` 逐 batch 写入状态。完整契约见 [cpotrf_batched 接口说明](../../docs/zh/cpotrf_batched.md)。

## 目录结构介绍

```text
cpotrf_batched/
├── CMakeLists.txt           # 测试目标构建配置（按 SOLVER_TEST_ARCH=arch35 门控）
├── cpotrf_batched_test.cpp  # CholeskyTest::Run 薄入口（fixture_runner 驱动全部用例）
├── st/                      # 声明式冒烟用例：cases.json（参数 + accuracy 声明）+ golden.py（fixtures 规格）
└── assets/data/             # runner 生成的 fixtures 数据（manifest 与逐用例输入/golden）
```

## 编译运行

```bash
bash build.sh --ops=cpotrf_batched --soc=ascend950 --run
```

运行流程：`build.sh --run`（或 `python3 tests/common/solver_smoke/runner.py --op cpotrf_batched --build build --soc ascend950pr`）由 `st/cases.json` + `st/golden.py` 生成 fixtures 用例到 `assets/data/` → `cpotrf_batched_test` 执行 NPU 调用与逐位确定性检查 → runner 按 `st/cases.json` 的 accuracy 声明（`strategy: residual`，LAPACK 后向残差口径，判定实现见 `tests/common/solver_smoke/compare.py`）校验。

- 完整数值/契约门禁与可配置维数、batch、padding 的通用测试见 [tests/cholesky](../cholesky/README.md)。
