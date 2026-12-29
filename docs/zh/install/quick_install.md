# 环境部署

您在学习QuickStart或各类教程操作之前，请先参考下面步骤完成基础环境搭建，确保已安装NPU驱动、固件和CANN软件（`Ascend-cann-toolkit`和`Ascend-cann-ops`）等。

## 环境安装

本项目提供多种搭建昇腾环境的方式，请按需选择。

> **说明**：本文提到的编译态和运行态含义如下，请根据实际情况选择。
>
> - 编译态：针对仅编译本项目不运行的场景，只需安装CANN toolkit包。
> - 运行态：针对运行本项目的场景（编译运行或纯运行），需安装驱动与固件、CANN toolkit包、CANN ops包。

|  安装方式  |  使用说明  |  使用场景  |
| ----- | ------ | ------ |
|  CANNLab  | 一站式开发平台，提供在线直接运行的昇腾环境，无需手动安装。<br>当前可提供单机算力，**默认安装最新商发版CANN包**。 | 适用于没有昇腾设备的开发者。|
|  Docker  | Docker镜像是一种高效部署方式，已预集成CANN包和必备依赖。<br>当前仅适用于Atlas A2系列产品，OS仅支持Ubuntu操作系统。**默认安装最新商发版CANN包**。 |适用有昇腾设备，需要快速搭建环境的开发者。|
|  手动安装  | 手动安装CANN包和基础依赖，灵活性高。 |适用有昇腾设备，想体验手动安装CANN包或体验最新master分支能力的开发者。|

### 方式1：CANNLab

对于无昇腾设备的开发者，可直接使用CANNLab云开发环境，即“**一站式开发平台**”，该平台为您提供在线可直接运行的昇腾环境，环境中已安装必备的驱动固件、软件包和依赖，无需手动安装。

> **说明**：环境默认安装最新商发版CANN包，源码下载时注意与软件配套。更多关于开发平台的介绍请参考[CANNLab指导](https://gitcode.com/org/cann/discussions/54)。

1. 进入开源项目，单击“`CANNLab`”按钮，使用已认证过的华为云账号登录。若未注册或认证，请根据页面提示进行注册和认证。

   <img src="../figures/cloudIDE.png" alt="云平台"  width="750px" height="85px">

2. 根据页面提示创建NPU环境并配置规格，启动云开发环境后，单击“`连接 > CANNLab`”进入一站式开发平台。

   当前开源项目资源默认在`/mnt/workspace/gitCode/${gitCode_id}`目录下，\$\{gitCode\_id\}表示开发者个人gitCode账号。

   <img src="../figures/webIDE.png" alt="云平台"  width="1000px" height="150px">

### 方式2：Docker部署

对于有昇腾设备的开发者，若您想快速搭建昇腾环境，可使用Docker镜像部署。

> **说明**：
>
> - 镜像文件比较大，下载需要一定时间，请您耐心等待。关于docker命令的选项介绍可通过`docker --help`查询。
> - 环境默认安装最新商发版CANN包，源码下载时注意与软件配套。

1.**安装驱动与固件（运行态依赖）**

宿主机上昇腾驱动与固件的下载和安装操作请参考《[CANN软件安装指南](https://www.hiascend.com/document/redirect/CannCommunityInstWizard)》中“准备软件包”和“安装NPU驱动和固件”章节。驱动与固件是运行态依赖，若仅编译算子，可以不安装。

2.**下载镜像**

- 步骤1：以 root 用户登录宿主机。安装支持多平台镜像的 Docker。执行下方的 `docker pull --platform` 前，用 `docker version` 确认客户端和服务端可协商的 API 版本至少为 1.32。
- 步骤2：从[昇腾镜像仓库](https://www.hiascend.com/developer/ascendhub/detail/17da20d1c2b6493cb38765adeba85884)拉取已预集成CANN软件包及`ops-solver`所需依赖的镜像。命令如下，根据实际架构选择：

    ```bash
    # 示例：拉取ARM架构的CANN开发镜像（tag 以根目录 README 版本配套表为准）
    docker pull --platform=arm64 swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:9.0.0-910b-ubuntu22.04-py3.10-ops
    # 示例：拉取X86架构的CANN开发镜像（tag 以根目录 README 版本配套表为准）
    docker pull --platform=amd64 swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:9.0.0-910b-ubuntu22.04-py3.10-ops
    ```

3.**运行Docker**

拉取镜像后，需要以特定参数启动容器，以便容器内能访问宿主的昇腾设备。

```bash
docker run --name cann_container --device /dev/davinci0 --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc -v /usr/local/dcmi:/usr/local/dcmi -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi -v /usr/local/Ascend/driver/lib64/:/usr/local/Ascend/driver/lib64/ -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info -v /etc/ascend_install.info:/etc/ascend_install.info -it swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:9.0.0-910b-ubuntu22.04-py3.10-ops bash
```

| 参数 | 说明 | 注意事项 |
| :--- | :--- | :--- |
| `--name cann_container` | 为容器指定名称，便于管理。 | 可自定义。 |
| `--device /dev/davinci0` | 核心：将宿主机的NPU设备卡映射到容器内，可指定映射多张NPU设备卡。 | 必须根据实际情况调整：`davinci0`对应系统中的第0张NPU卡。请先在宿主机执行 `npu-smi info`命令，根据输出显示的设备号（如`NPU 0`, `NPU 1`）来修改此编号。|
| `--device /dev/davinci_manager` | 映射NPU设备管理接口。 | - |
| `--device /dev/devmm_svm` | 映射设备内存管理接口。 | - |
| `--device /dev/hisi_hdc` | 映射主机与设备间的通信接口。 | - |
| `-v /usr/local/dcmi:/usr/local/dcmi` | 挂载设备容器管理接口（DCMI）相关工具和库。 | - |
| `-v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi` | 挂载`npu-smi`工具。 | 使容器内可以直接运行此命令来查询NPU状态和性能信息。|
| `-v /usr/local/Ascend/driver/lib64/:/usr/local/Ascend/driver/lib64/` | 关键挂载：将宿主机的NPU驱动库映射到容器内。 | - |
| `-v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info` | 挂载驱动版本信息文件。 | - |
| `-v /etc/ascend_install.info:/etc/ascend_install.info` | 挂载CANN软件安装信息文件。 | - |
| `-it` | `-i`（交互式）和 `-t`（分配伪终端）的组合参数。 | - |
| `swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:9.0.0-910b-ubuntu22.04-py3.10-ops` | 指定要运行的Docker镜像。 |请确保此镜像名和标签（tag）与你通过`docker pull`拉取的镜像完全一致。 |
| `bash` | 容器启动后立即执行的命令。 | - |

### 方式3：手动安装

对于有昇腾设备的开发者，若您想手动搭建昇腾环境，请参考下述步骤。

#### 安装软件

- **场景1：基于CANN weekly版本体验最新master能力或开发**

    1. **安装驱动与固件（运行态依赖）**

        下载和安装操作请参考《[CANN软件安装指南](https://www.hiascend.com/document/redirect/CannCommunityInstWizard)》中“准备软件包”和“安装NPU驱动和固件”章节。驱动与固件是运行态依赖，若仅编译算子，可以不安装。

    2. **安装CANN包**

        请参考《[CANN快速安装](https://www.hiascend.com/cann/download)》，选择`Weekly版本`，并根据产品系列、CPU架构、操作系统等下载对应包，最后参考页面提供的命令完成安装。

- **场景2：基于CANN 稳定版本体验分支能力或开发**

    请参考《[CANN快速安装](https://www.hiascend.com/cann/download)》，选择`稳定版本`（仅支持CANN 8.5.0及后续版本），并根据产品系列、CPU架构、操作系统等下载对应包，最后参考页面提供的命令完成安装。

> 说明：若《CANN快速安装》页面提供的命令以 `./` 开头执行 `.run` 包，请先对下载的 `.run` 包执行 `chmod +x` 赋予可执行权限。

#### 安装基础依赖

本项目基础依赖如下，注意满足版本号要求。

- python >= 3.7.0（建议版本 <= 3.10；测试数据脚本依赖 numpy/scipy，见 requirements.txt）
- gcc >= 7.3.0。使用 GCC 构建 sgetrf、sgetri、sgetri_batched、smatinv_batched 的测试程序时，需要 GCC 9 或更新版本的 g++ 和配套 libstdc++。这些程序使用 C++17 的 std::filesystem，当前测试目标未额外链接 libstdc++fs。
- cmake >= 3.16.0；以下两种情况需要 cmake >= 3.18：
  1. 运行包含 sgetrf、sgetri、sgetri_batched、smatinv_batched 测试的 `bash build.sh --run`——这四个测试目录的 CMakeLists 显式声明了 `cmake_minimum_required(3.18)`，并在 `find_path`/`find_library` 中使用了 CMake 3.18 新增的 `REQUIRED` 参数；
  2. Ascend 950 系列上包含实数 QR 或 Cholesky 内核的构建（含全量构建）。`cmake/third_party/catlass-fetch.cmake` 使用了 CMake 3.18 新增的 FetchContent `SOURCE_SUBDIR` 选项。

  `TARGET_DIRECTORY` 源属性仅 cheevj 测试使用且有 `CMAKE_VERSION` 守卫，3.16 即可配置，仅损失 -O2/-O3 源级优化。
- pigz（可选；本仓 .run 包以 makeself `--nocomp` 生成、不压缩，当前构建链不使用 pigz，可跳过）
- dos2unix
- make
- patch
- pre-commit（可选；仅用于编码贡献的本地质量门禁）。仓库要求 pre-commit 4.0.0 或更新版本，运行门禁请使用 Python 3.9 或更新版本。若 CANN 环境使用 Python 3.7 或 3.8，可在单独的虚拟环境安装并运行门禁。安装与用法见[贡献指南](../../../CONTRIBUTING.md)「提交前本地质量门禁」。
- LAPACK（Ascend 950 上的 `tests/complex_qr` 和 C++ 一致性测试基础库 `tests/common/framework` 需要。缺少时，`tests/complex_qr` 的 `find_package(LAPACK REQUIRED)` 会在配置阶段失败，见 issue #373。Debian/Ubuntu 安装 `liblapack-dev` 和 `libblas-dev`，RHEL/openEuler 安装 `lapack-devel` 和 `blas-devel`）
- GoogleTest（Ascend 950 上 `tests/sgetrf`、`tests/cgetrf`、`tests/syevj` 和 `tests/syevj_batched` 的 LAPACK 对比测试需要。Debian/Ubuntu 安装 `libgtest-dev`，RHEL/openEuler 安装 `gtest-devel`，也可用仓库根目录的 `install_deps.sh` 一并安装测试依赖）

> **SoC 覆盖概览**：`--soc` 取值必须带 `ascend` 前缀（`ascend910b`/`ascend910_93`/`ascend950`/`ascend310p`），各取值对应的算子族覆盖见 [QuickStart 的 --soc 说明](../../QUICKSTART.md#2---soc-应该填什么) 与 [SoC 覆盖概览](../../QUICKSTART.md#各-soc-的算子覆盖概览)。

上述依赖请按以下步骤准备：

1. 下载源码。

    下载与CANN版本配套的分支源码，命令如下，\$\{tag\_version\}替换为分支标签名。

    ```bash
    git clone -b ${tag_version} https://gitcode.com/cann/ops-solver.git
    ```

2. 安装依赖。

    请使用系统包管理器（如 apt、yum）安装上述基础依赖。若系统 Python 由发行版管理（如 Ubuntu 24.04、Debian 12），请先在源码根目录创建并激活虚拟环境。若系统缺少 `venv` 模块，可先安装发行版提供的 `python3-venv` 软件包。

    ```bash
    python3 -m venv .venv
    source .venv/bin/activate
    python3 -m pip install -r requirements.txt
    ```

    在同一个已激活虚拟环境的终端中执行后续构建和样例命令。如需用 `bash install_deps.sh` 一并安装系统构建依赖和 Python 依赖，请先激活虚拟环境再执行脚本。

> **说明**：`${arch}` 表示 CPU 架构（如 `aarch64`、`x86_64`）；`${install_path}` 表示 CANN 安装路径，root 用户默认安装在 `/usr/local/Ascend`。下文命令中的这两个变量请替换为实际值。

## 环境验证

安装完CANN包后，需验证环境和驱动是否正常。

- **检查NPU设备**

    ```bash
    # 运行npu-smi，若能正常显示设备信息，则驱动正常
    npu-smi info
    ```

- **检查CANN版本**

    ```bash
    # 查看CANN toolkit包版本信息（默认路径安装），CANNLab场景下将/usr/local替换为/home/developer
    cat /usr/local/Ascend/cann/${arch}-linux/ascend_toolkit_install.info
    # 查看CANN ops包版本信息（默认路径安装），CANNLab场景下将/usr/local替换为/home/developer
    cat /usr/local/Ascend/cann/${arch}-linux/ascend_ops_install.info
    ```

## 环境变量配置

按需选择合适的命令使环境变量生效。

```bash
# 默认路径安装，以root用户为例（非root用户，将/usr/local替换为${HOME}）
source /usr/local/Ascend/cann/set_env.sh
# 指定路径安装
# source ${install_path}/cann/set_env.sh
```
