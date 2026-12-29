# Ssyevj

[English](README_en.md) · [接口与调用示例](../../docs/zh/syevj.md) · [Jacobi 公共参数](../utils/jacobi/README.md)

Ssyevj 在 Ascend 950 上求解单个 FP32 实对称矩阵的全部特征值，可选计算特征向量。

## 实现

[Host 入口](arch35/ssyevj_host.cpp)检查参数、规划工作区并选择核数。[共享结构](arch35/ssyevj_tiling_data.h)定义分块大小、下发参数和返回结果。[设备入口](arch35/ssyevj_kernel.cpp)为每个非空矩阵启动一次 Kernel。

- $1 \le n \le 32$ 时，单个向量核用 SIMT 在统一缓冲区（UB）中完成全部 Jacobi 扫描。
- $n > 32$ 时，每轮按[轮转规则](arch35/ssyevj_kernel.h)将 $16 \times 16$ 对角块两两配对。向量核在 UB 中对每个 $32 \times 32$ 子矩阵做局部旋转，累积变换 $J_i$。[Cube 核](arch35/ssyevj_cube.h)用 FP32 矩阵乘法计算 $A_{ij} \leftarrow J_i^T A_{ij} J_j$，并将结果及其转置写回两个对称位置。VECTOR 模式还会更新 $Q_i \leftarrow Q_i J_i$，输出前按列归一化。

## 运行测试

在仓库根目录执行。Host 单元测试无需 NPU。设备测试需要先[配置 CANN 并安装 GoogleTest、LAPACK 和 BLAS](../../docs/zh/install/quick_install.md)。

```bash
# Host 单元测试
python3 -m pytest -q tests/syevj/ut tests/common/test_host_framework_lapack.py

# 构建并运行 C 接口测试和设备测试
NPU_DEVICE_ID=0 bash build.sh --soc=ascend950 --ops=syevj --run
```

构建后可用 GoogleTest 过滤器单独运行用例。第一条命令中的 `dense_lower_33` 可替换为 CSV 内任一 `case_name`。

```bash
# 33 阶稠密矩阵，读取下三角
NPU_DEVICE_ID=0 GTEST_FILTER='Cases/SsyevjLapack.MatchesLapackReference/dense_lower_33' \
    ctest --test-dir build -R '^ssyevj_lapack$' -V

# 2049 阶分块回归
NPU_DEVICE_ID=0 GTEST_FILTER='SsyevjTest.DenseMatrixSpansMultiplePanelsPerVectorCore' \
    ctest --test-dir build -R '^ssyevj_lapack$' -V
```

## 测试用例

[设备测试](../../tests/syevj/syevj_lapack_test.cpp)启动时读取 [ssyevj_test.csv](../../tests/syevj/ssyevj_test.csv)，每行注册一个用例。保留表头，字段不加引号，上下三角分行填写。只修改 CSV 后可直接重跑。每个用例都运行 VECTOR 和 NOVECTOR，并按[精度判据](../../docs/zh/syevj.md#精度与测试)与 LAPACK 对比。

| 字段 | 填写规则 |
|---|---|
| `case_name` | 唯一的用例名，仅含英文字母、数字和下划线 |
| `matrix_type` | `ZERO`、`INDEFINITE`、`RANK_ONE`、`TRIDIAGONAL`、`CLUSTERED` 或 `DENSE` |
| `uplo` | `LOWER` 读取下三角，`UPPER` 读取上三角 |
| `n` | 正整数矩阵阶数，`INDEFINITE` 固定为 2 |
| `scale_exponent` | 整数 $e$，范围为 -149 到 127。`DENSE` 的随机元素和 `CLUSTERED` 的扰动乘以 $2^e$，其余类型填 0 |

C++ 中另有参数校验、收敛边界和 2049 阶回归用例。后者覆盖同一向量核处理多对分块和末尾分块不足的情况。它比较上三角 VECTOR 与下三角 NOVECTOR 的全部特征值，并抽查第 0、1024、2048 列的单位长度和 $Aq_j-W[j]q_j$ 的残差，跳过 `DSYEV` 和完整矩阵重构。
