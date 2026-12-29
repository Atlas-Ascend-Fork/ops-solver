# Xsytrf 接口测试

```text
xsytrf/
├── CMakeLists.txt
├── xsytrf_test.cpp
├── xsytrf_lapack_test.cpp
├── st/
│   ├── xsytrf_boundary.cpp
│   └── xsytrf_cases.inc
└── ut/
```

在仓库根目录执行以下命令。Host 用例通过 ACL 桩校验接口签名和参数处理，无需 NPU。

```bash
python3 -m pytest -q tests/xsytrf/ut
```

设备测试需要 Ascend 950、已加载的 CANN 环境及仓库测试框架依赖的 GoogleTest、LAPACK 和 BLAS。

```bash
bash build.sh --soc=ascend950 --ops=xsytrf --run
```

`XsytrfBufferSize` 检查空问题、尺寸、计算类型与空输出。计算用例覆盖上下三角、禁用主元、行列交换、二阶主元、奇异矩阵和短工作区。测试按逆序还原每次消元和行列交换，检查重建矩阵与输入的误差、`ipiv` 配对规则和 `info`。复对称矩阵使用普通转置。

实数和复数均覆盖 FP32 与 FP64。FP32 在设备上计算，FP64 同步计算流后使用 Host 工作区执行双精度计算。

同一条命令还会运行独立的 `xsytrf_lapack_test`。原有 432 组参数化用例对照 LAPACK 的 `xSYTRF`，覆盖 1 至 257 阶的 8 种阶数。逐例核对 `info`，按各自主元重建矩阵，要求 `‖A重建 − A‖₁ / (n·eps·‖A‖₁) < 30`，其中 eps 为实部类型的机器精度。零矩阵要求重建误差为零。主元序列相同时还比较分解因子。64 组禁用主元的用例先确认 LAPACK 未做交换且只使用一阶块。

## 开发自检

`xsytrf_lapack_test.cpp` 引入 `st/xsytrf_cases.inc`，生成并注册 L0、L1 参数化用例。`st/xsytrf_boundary.cpp` 覆盖 L0、L1 的空矩阵和 L2 的异常输入。三个级别的用例与原有 `Reference` 用例均由 `xsytrf_lapack_test` 执行。

共 51 项 Host UT。其中 45 项覆盖双精度实数和复数分解、主元保留与交换、退化块、非法枚举、工作区容量边界、环境和流查询失败、地址属性及范围查询失败，以及矩阵、主元和 info 传输失败。另外 6 项分别在 `-O0` 和 `-O2` 下检查除法的取值范围、非规格化数处理和无穷大分量的符号。

`UnitInfComponent` 用例直接验证 FP32 和 FP64 的正负无穷分别映射到 +1 和 −1，正负零、NaN 和有限边界值均返回正零。请在 Ascend 950 上执行上述设备命令，验证 SIMT 内核可编译，并运行原有用例和下表中的系统测试。

地址属性用例验证运行时无法识别普通 Host 地址时，合法句柄、两个工作区大小输出及 FP64 Host 工作区仍可用。已识别的 Device 地址不能用作这些 Host 参数。未对齐的 Host 工作区或无法确认 Device 归属的输入矩阵仍会被拒绝。

`workspace_limit` 只查询字节数，不分配大矩阵。64 位 Host 上可容纳最大阶矩阵的工作区也能容纳其主元数组。使用支持 `-m32` 的编译器运行同一套 Host UT 时，11,585 阶复数 FP64 矩阵加上主元数组会超过 32 位 `PTRDIFF_MAX`，验证查询返回参数错误并保留输出值。

| 级别 | 数量 | 检查内容 |
| --- | ---: | --- |
| L0 | 7 | 快速覆盖四种数据类型、上下三角和空矩阵 |
| L1 | 577 | 6 种阶数、上下三角、四种类型、两种列跨度与对角占优、随机、奇异、无主元、二阶主元和交换主元的组合，另含带填充的空矩阵 |
| L2 | 14 | 异常输入的返回值、info 写入规则和未使用区域保护 |

每组非空参数化用例均检查工作区查询返回的 Host 和 Device 字节数。可直接比较输出时，最大元素差除以参考结果最大元素绝对值与 1 的较大值，要求不超过 `64 * n * eps`。随机矩阵出现不同的合法主元序列时，分别核对两端的重建残差。

加载 CANN 环境后，可在仓库根目录单独运行某一级。将下面两处 `L0` 一起换成 `L1` 或 `L2` 即可切换级别。

```bash
GTEST_FILTER='L0/*:XsytrfBoundary.L0_*' bash build.sh --soc=ascend950 --ops=xsytrf --run
```
