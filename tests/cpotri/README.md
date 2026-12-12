# cpotri 样例（Ascend 950 C API）

## 算子描述

- 本样例驱动 [aclsolverCpotri](../../docs/zh/cpotri.md)（使用已有 Cholesky 因子对复数 Hermitian 正定矩阵求逆，含 `aclsolverCpotri_bufferSize` workspace 查询），按 fixtures 清单逐用例完成因子装载、LOWER/UPPER 求逆与逐位确定性检查。
- 输入须为 aclsolverCpotrf 输出的因子；矩阵为 COMPLEX64、Device 列主序；`n ∈ [0, 4096]`，`lda >= max(1, n)`，padding 保留；`devInfo` 逐次写入。完整契约见 [cpotri 接口说明](../../docs/zh/cpotri.md)。

## 目录结构介绍

```text
cpotri/
├── CMakeLists.txt   # 测试目标构建配置（按 SOLVER_TEST_ARCH=arch35 门控）
├── cpotri_test.cpp  # CholeskyTest::Run 薄入口（fixture_runner 驱动全部用例）
├── st/              # 声明式冒烟用例：cases.json（参数 + accuracy 声明）+ golden.py（fixtures 规格）
└── assets/data/     # runner 生成的 fixtures 数据（manifest 与逐用例输入/golden）
```

## 编译运行

```bash
bash build.sh --ops=cpotri --soc=ascend950 --run
```

运行流程：`build.sh --run`（或 `python3 tests/common/solver_smoke/runner.py --op cpotri --build build --soc ascend950pr`）由 `st/cases.json` + `st/golden.py` 生成 fixtures 用例到 `assets/data/` → `cpotri_test` 执行 NPU 调用与逐位确定性检查 → runner 按 `st/cases.json` 的 accuracy 声明（`strategy: residual`，LAPACK 后向残差口径，判定实现见 `tests/common/solver_smoke/compare.py`）校验。

- 完整数值/契约门禁与可配置维数、batch、padding 的通用测试见 [tests/cholesky](../cholesky/README.md)。
