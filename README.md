# ops-solver

## 🔥Latest News

- [2026/04] ops-solver项目上线。

## 🚀概述
ops-solver 是基于昇腾NPU芯片的高级数值求解算子库，提供包括矩阵分解、矩阵求逆、特征值计算、特征向量计算、线性方程组求解等功能。

## ⚡快速开始

前置条件：

- 已按[环境部署](docs/zh/install/quick_install.md)完成 NPU 驱动安装，并安装与源码配套的 CANN Toolkit（已验证版本见下方[版本配套](#版本配套)表格；公网用户从 [CANN 官网下载中心](https://www.hiascend.com/cann/download)选择对应软件包）。
- host 侧构建依赖（Python/GCC/CMake 等）可用仓库根目录的 `install_deps.sh` 一次装齐，详见[环境准备](#️环境准备)。
- 部分算子当前仅支持特定硬件（如 complex_qr 系列仅 Ascend 950 系列），各算子的 SoC 覆盖以 `docs/QUICKSTART.md` 的「各 SoC 的算子覆盖概览」为准。

以 `cmatinv_batched` 算子为例，最小验证流程如下（输入矩阵、测试数据生成与结果校验均由测试工程自动完成）：

```bash
# 1. 编译指定算子、依赖及测试，并在 build_out 生成按需构建的 run 包。打全量包时省略 --ops。
bash build.sh --pkg --soc=ascend950 --ops=cmatinv_batched

# 2. 编译并运行算子样例：自动生成 3x3 输入矩阵、调用 aclsolverCmatinvBatched 求逆并校验
bash build.sh --soc=ascend950 --ops=cmatinv_batched --run
```

预期输出包含 step 1 的数据生成提示、step 3 的 `[Success]`/`[PASS]` 结论，以及 `--run` 结束时的 `Passed / Failed / Skipped` 汇总（Passed 为 0 则环境有问题，对照[快速入门](docs/QUICKSTART.md)排查）。在用户工程中调用算子的完整示例见[快速入门](docs/QUICKSTART.md)。

## 📌版本配套

当前仓库已验证通过的社区版 CANN Toolkit 如下：

| CANN 版本 | 时间戳 | 验证结果 | 下载链接 |
| --- | --- | --- | --- |
| `9.0.0` | `20260422000325096` | ✅ PASS | [aarch64](https://ascend.devcloud.huaweicloud.com/artifactory/cann-run-mirror/software/legacy/20260422000325096/Ascend-cann-toolkit_9.0.0_linux-aarch64.run) / [x86_64](https://ascend.devcloud.huaweicloud.com/artifactory/cann-run-mirror/software/legacy/20260422000325096/Ascend-cann-toolkit_9.0.0_linux-x86_64.run)（仅内部镜像环境可达） |

请根据实际 CPU 架构，从上述链接目录中自行选择对应的 `.run` 安装包；公网用户请使用下方「环境准备」中的 [CANN 官网下载中心](https://www.hiascend.com/cann/download)，按产品系列、CPU 架构与操作系统选择对应版本的软件包。

## 🛠️环境准备

[环境部署](docs/zh/install/quick_install.md)是体验本项目能力的前提，请先完成NPU驱动、CANN包安装等，确保环境正常。

CANN 软件包（toolkit / ops 包）请从 [CANN 官网下载中心](https://www.hiascend.com/cann/download) 获取，并按产品系列、CPU 架构、操作系统选择与硬件匹配的版本。

host 侧构建依赖（Python/GCC/CMake/pigz/patch/LAPACK/GoogleTest）可由仓库根目录的 `install_deps.sh` 一次装齐。其中 LAPACK 由 `tests/complex_qr`（Ascend 950）测试目标和 C++ 一致性测试基础库 `tests/common/framework`（以 LAPACK 为参考实现）需要，GoogleTest 由使用 C++ 一致性测试基础库（`tests/common/framework`）的测试需要，目前是 `tests/sgetrf`、`tests/cgetrf` 的 LAPACK 对比测试（Ascend 950）。`tests/complex_qr` 缺少 LAPACK 时，该测试工程 configure 阶段的 `find_package(LAPACK REQUIRED)` 会直接失败（issue #373）。

## ⬇️源码下载

环境准备好后，下载与CANN版本配套的分支源码，命令如下，\$\{tag\_version\}替换为分支标签名。

> 说明：若环境中已存在配套分支源码，**可跳过本步骤**，例如CANNLab默认已提供最新商发版CANN对应的源码。

```bash
git clone -b ${tag_version} https://gitcode.com/cann/ops-solver.git
```

说明：对于CANNLab云开发环境，已默认提供最新商发CANN版本配套的源码，如需获取其他版本源码，参考上述命令获取。

## 📖学习教程

- [快速入门](docs/QUICKSTART.md)：从零开始快速体验项目核心基础能力，涵盖源码编译、算子调用、开发与调试等操作。

## 💬相关信息

- [目录结构](docs/zh/install/dir_structure.md)
- [接口列表](docs/api_list.md)
- Ascend 950 复数 QR 与最小二乘：[Cgeqrf](docs/zh/cgeqrf.md)、[Cungqr](docs/zh/cungqr.md)、[Cunmqr](docs/zh/cunmqr.md)、[CCgels](docs/zh/ccgels.md)；[构建与测试](tests/complex_qr/README.md)。
- [贡献指南](CONTRIBUTING.md)
- [安全声明](SECURITY.md)
- [许可证](LICENSE)
- [第三方组件许可声明](docs/THIRD_PARTY.md)：含随源码编入 `libops_solver.so` 的 PACO GEQRF（GPL-3.0-or-later 双许可）成分清单与分发义务边界
- [所属SIG](https://gitcode.com/cann/community/tree/master/CANN/sigs/ops-linear-algebra)

## 🤝联系我们

本项目功能和文档正在持续更新和完善中，建议您关注最新版本。

- **问题反馈**：通过GitCode[【Issues】](https://gitcode.com/cann/ops-solver/issues)提交问题。
- **社区互动**：通过GitCode[【讨论】](https://gitcode.com/cann/ops-solver/discussions)参与交流。
- **技术专栏**：通过GitCode[【Wiki】](https://gitcode.com/cann/ops-solver/wiki)获取技术文章，如系列化教程、优秀实践等。
