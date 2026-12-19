# cpotrs_batched 样例（Ascend 950 C API）

## 算子描述

- 本样例驱动 [aclsolverCpotrsBatched](../../docs/zh/cpotrs_batched.md)（Device 指针数组批量单 RHS 求解），按 fixtures 清单逐用例完成指针数组装载、LOWER/UPPER 求解与逐位确定性检查。
- 输入须为 aclsolverCpotrfBatched 输出的因子；矩阵为 COMPLEX64、Device 列主序；`n ∈ [0, 4096]`，`batchSize ∈ [0, 1000000]`；`info` 为 Device `int*`，入口按 `max(1, batchSize)` 个 int 校验容量（#670），当前实现只写首槽 `info[0]`（成功 0 / 参数错误为负编号）。完整契约见 [cpotrs_batched 接口说明](../../docs/zh/cpotrs_batched.md)。

## 目录结构介绍

```text
cpotrs_batched/
├── CMakeLists.txt          # 测试目标构建配置（按 SOLVER_TEST_ARCH=arch35 门控）
├── cpotrs_batched_test.cpp # CholeskyTest::Run 薄入口（fixture_runner 驱动全部用例）
├── st/                     # 声明式冒烟用例：cases.json（参数 + accuracy 声明）+ golden.py（fixtures 规格）
└── assets/data/            # runner 生成的 fixtures 数据（manifest 与逐用例输入/golden）
```

## 编译运行

```bash
bash build.sh --ops=cpotrs_batched --soc=ascend950 --run
```

运行流程：`build.sh --run`（或 `python3 tests/common/solver_smoke/runner.py --op cpotrs_batched --build build --soc ascend950pr`）由 `st/cases.json` + `st/golden.py` 生成 fixtures 用例到 `assets/data/` → `cpotrs_batched_test` 执行 NPU 调用与逐位确定性检查 → runner 按 `st/cases.json` 的 accuracy 声明（`strategy: residual`，LAPACK 后向残差口径，判定实现见 `tests/common/solver_smoke/compare.py` 与 `tests/utils/cholesky/fixtures.py`）校验。

> **磁盘与内存提示**：CI 冒烟只跑 panel/边界规模用例（n ≤ 865、batch ≤ 17），数据量在百 MB 级。两个 `n=1100`、`batch=257` 的大批量回归用例已随套件以 `smoke: false` 声明保留（约 17 GiB 输入与 golden，生成期间峰值主机内存接近 10 GiB），执行前请确认磁盘与内存充足：
>
> ```bash
> python3 tests/common/solver_smoke/runner.py --op cpotrs_batched --build build \
>     --soc ascend950pr --case cpotrs_batched_1100_upper_257 --case cpotrs_batched_1100_lower_257
> ```

- 完整数值/契约门禁与可配置维数、batch、RHS、padding 的通用测试见 [tests/cholesky](../cholesky/README.md)。
