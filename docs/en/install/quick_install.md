# Environment Deployment

Before learning QuickStart or performing various tutorial operations, complete the basic environment setup by referring to the following steps first, and ensure that the NPU driver, firmware, and CANN software (`Ascend-cann-toolkit` and `Ascend-cann-ops`) have been installed.

## Environment Installation

This project provides multiple ways to set up an Ascend environment. Select as needed.

> **Note**: the meanings of the build-time and run-time states mentioned in this document are as follows. Select based on the actual situation.
>
> - Build-time state: for the scenario of only compiling this project without running it, only the CANN toolkit package needs to be installed.
> - Run-time state: for the scenario of running this project (compile-and-run or run-only), the driver and firmware, the CANN toolkit package, and the CANN ops package need to be installed.

|  Installation Method  |  Usage  |  Scenario  |
| ----- | ------ | ------ |
|  CANNLab  | One-stop development platform, providing an online, directly runnable Ascend environment, with no manual installation required.<br>Currently provides single-machine computing power, and **installs the latest commercial release CANN package by default**. | Suitable for developers without Ascend devices.|
|  Docker  | A Docker image is an efficient deployment method, with the CANN package and required dependencies pre-integrated.<br>Currently applicable only to Atlas A2 products, and the OS supports only Ubuntu. **Installs the latest commercial release CANN package by default**. |Suitable for developers with Ascend devices who need to quickly set up the environment.|
|  Manual installation  | Manually installs the CANN package and basic dependencies, with high flexibility. |Suitable for developers with Ascend devices who want to manually install the CANN package or experience the latest master branch capabilities.|

### Method 1: CANNLab

For developers without Ascend devices, directly use the CANNLab cloud development environment, that is, the "**one-stop development platform**". The platform provides an online, directly runnable Ascend environment, and the environment has the required drivers, firmware, software packages, and dependencies installed, with no manual installation required.

> **Note**: the environment installs the latest commercial release CANN package by default, and pay attention to software matching when downloading the source code. For more introduction to the development platform, see the [CANNLab guide](https://gitcode.com/org/cann/discussions/54).

1. Enter the open-source project, click the "`CANNLab`" button, and log in with a certified Huawei Cloud account. If you have not registered or been certified, register and get certified following the page prompts.

   <img src="../../zh/figures/cloudIDE.png" alt="Cloud platform"  width="750px" height="85px">

2. Create the NPU environment and configure the specifications following the page prompts. After the cloud development environment starts, click "`Connect > CANNLab`" to enter the one-stop development platform.

   The open-source project resources are located in the `/mnt/workspace/gitCode/${gitCode_id}` directory by default, where \$\{gitCode\_id\} represents the developer's personal gitCode account.

   <img src="../../zh/figures/webIDE.png" alt="Cloud platform"  width="1000px" height="150px">

### Method 2: Docker Deployment

For developers with Ascend devices who want to quickly set up an Ascend environment, deploy with a Docker image.

> **Note**:
>
> - The image file is relatively large, and downloading takes some time. Please wait patiently. For the options of docker commands, query with `docker --help`.
> - The environment installs the latest commercial release CANN package by default, and pay attention to software matching when downloading the source code.

1.**Install the driver and firmware (run-time dependency)**

For downloading and installing the Ascend driver and firmware on the host machine, refer to the "Prepare Software Packages" and "Install the NPU Driver and Firmware" chapters in the [CANN Software Installation Guide](https://www.hiascend.com/document/redirect/CannCommunityInstWizard). The driver and firmware are run-time dependencies and do not need to be installed if you are only compiling operators.

2.**Download the image**

- Step 1: log in to the host machine as the root user. Install a Docker that supports multi-platform images. Before executing `docker pull --platform` below, use `docker version` to confirm that the negotiable API version of the client and server is at least 1.32.
- Step 2: pull the image with the CANN package and the dependencies required by `ops-solver` pre-integrated from the [Ascend image repository](https://www.hiascend.com/developer/ascendhub/detail/17da20d1c2b6493cb38765adeba85884). The commands are as follows, selected by the actual architecture:

    ```bash
    # Example: pull the ARM-architecture CANN development image (the tag is subject to the version compatibility table in the root directory README)
    docker pull --platform=arm64 swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:9.0.0-910b-ubuntu22.04-py3.10-ops
    # Example: pull the X86-architecture CANN development image (the tag is subject to the version compatibility table in the root directory README)
    docker pull --platform=amd64 swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:9.0.0-910b-ubuntu22.04-py3.10-ops
    ```

3.**Run Docker**

After the image is pulled, start the container with specific parameters so that the container can access the Ascend devices of the host.

```bash
docker run --name cann_container --device /dev/davinci0 --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc -v /usr/local/dcmi:/usr/local/dcmi -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi -v /usr/local/Ascend/driver/lib64/:/usr/local/Ascend/driver/lib64/ -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info -v /etc/ascend_install.info:/etc/ascend_install.info -it swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:9.0.0-910b-ubuntu22.04-py3.10-ops bash
```

| Parameter | Description | Precautions |
| :--- | :--- | :--- |
| `--name cann_container` | Specifies a name for the container for easy management. | Customizable. |
| `--device /dev/davinci0` | Core: maps the NPU device card of the host machine into the container, and multiple NPU device cards can be mapped. | Must be adjusted according to the actual situation: `davinci0` corresponds to the 0th NPU card in the system. First run the `npu-smi info` command on the host machine, and modify this number based on the device numbers displayed in the output (such as `NPU 0`, `NPU 1`).|
| `--device /dev/davinci_manager` | Maps the NPU device management API. | - |
| `--device /dev/devmm_svm` | Maps the device memory management API. | - |
| `--device /dev/hisi_hdc` | Maps the communication API between the host and device. | - |
| `-v /usr/local/dcmi:/usr/local/dcmi` | Mounts the tools and libraries related to the device container management API (DCMI). | - |
| `-v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi` | Mounts the `npu-smi` tool. | Allows running this command directly in the container to query NPU status and performance information.|
| `-v /usr/local/Ascend/driver/lib64/:/usr/local/Ascend/driver/lib64/` | Key mount: maps the NPU driver libraries of the host machine into the container. | - |
| `-v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info` | Mounts the driver version information file. | - |
| `-v /etc/ascend_install.info:/etc/ascend_install.info` | Mounts the CANN software installation information file. | - |
| `-it` | The combination of `-i` (interactive) and `-t` (allocating a pseudo terminal). | - |
| `swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:9.0.0-910b-ubuntu22.04-py3.10-ops` | Specifies the Docker image to run. |Ensure that this image name and tag are exactly the same as the image pulled through `docker pull`. |
| `bash` | The command executed immediately after the container starts. | - |

### Method 3: Manual Installation

For developers with Ascend devices who want to manually set up an Ascend environment, refer to the following steps.

#### Install the Software

- **Scenario 1: experience the latest master capabilities or develop based on a CANN weekly version**

    1. **Install the driver and firmware (run-time dependency)**

        For downloading and installation, refer to the "Prepare Software Packages" and "Install the NPU Driver and Firmware" chapters in the [CANN Software Installation Guide](https://www.hiascend.com/document/redirect/CannCommunityInstWizard). The driver and firmware are run-time dependencies and do not need to be installed if you are only compiling operators.

    2. **Install the CANN package**

        Refer to [CANN Quick Installation](https://www.hiascend.com/cann/download), select `Weekly version`, download the corresponding package based on the product series, CPU architecture, and operating system, and finally complete the installation by referring to the commands provided on the page.

- **Scenario 2: experience branch capabilities or develop based on a stable CANN version**

    Refer to [CANN Quick Installation](https://www.hiascend.com/cann/download), select `Stable version` (supporting only CANN 8.5.0 and later versions), download the corresponding package based on the product series, CPU architecture, and operating system, and finally complete the installation by referring to the commands provided on the page.

> Note: if the commands provided on the CANN Quick Installation page execute the `.run` package starting with `./`, first run `chmod +x` on the downloaded `.run` package to grant the executable permission.

#### Install Basic Dependencies

The basic dependencies of this project are as follows. Note that the version number requirements must be satisfied.

- python >= 3.7.0 (version <= 3.10 recommended; the test data scripts depend on numpy/scipy, see requirements.txt)
- gcc >= 7.3.0. When using GCC to build the test programs of sgetrf, sgetri, sgetri_batched, and smatinv_batched, g++ of GCC 9 or later and the matching libstdc++ are required. These programs use std::filesystem of C++17, and the current test targets do not additionally link libstdc++fs.
- cmake >= 3.16.0; cmake >= 3.18 is required in the following two cases:
  1. Running `bash build.sh --run` that includes the tests of sgetrf, sgetri, sgetri_batched, and smatinv_batched — the CMakeLists of these four test directories explicitly declare `cmake_minimum_required(3.18)`, and use the `REQUIRED` parameter newly added in CMake 3.18 in `find_path`/`find_library`;
  2. Ascend 950 builds with real QR or Cholesky kernels, including full builds. The FetchContent `SOURCE_SUBDIR` option used in `cmake/third_party/catlass-fetch.cmake` requires CMake 3.18.

  The `TARGET_DIRECTORY` source property is used only by the cheevj test and has a `CMAKE_VERSION` guard, so 3.16 can configure it, only losing the -O2/-O3 source-level optimizations.
- pigz (optional; the .run package of this repository is generated with makeself `--nocomp` and is not compressed, and the current build chain does not use pigz, so it can be skipped)
- dos2unix
- make
- patch
- pre-commit (optional; used only for the local quality gate of coding contributions). The repository requires pre-commit 4.0.0 or later, and use Python 3.9 or later to run the gate. If the CANN environment uses Python 3.7 or 3.8, install and run the gate in a separate virtual environment. For installation and usage, see "Local Quality Gate Before Submission" in the [Contribution Guide](../../../CONTRIBUTING_en.md).
- LAPACK (required by the Ascend 950 test target of `tests/complex_qr` and by the C++ conformance test framework `tests/common/framework`; the former is configured with `find_package(LAPACK REQUIRED)` in CMake and the configure phase fails directly when it is missing, see issue #373; install `liblapack-dev` on Debian/Ubuntu, `lapack-devel` on RHEL/openEuler, or install it together with `install_deps.sh` in the repository root directory)
- GoogleTest (required only by tests built on the C++ conformance test framework, currently the Ascend 950 LAPACK comparison tests of `tests/sgetrf` and `tests/cgetrf`; install `libgtest-dev` on Debian/Ubuntu, `gtest-devel` on RHEL/openEuler, or install it together with `install_deps.sh` in the repository root directory)

> **SoC coverage overview**: the value of `--soc` must carry the `ascend` prefix (`ascend910b`/`ascend910_93`/`ascend950`/`ascend310p`). For the operator family coverage corresponding to each value, see the [--soc description in QuickStart](../../QUICKSTART_en.md#2-what-to-fill-in-for---soc) and the [SoC coverage overview](../../QUICKSTART_en.md#operator-coverage-overview-of-each-soc).

Prepare the preceding dependencies by the following steps:

1. Download the source code.

    Download the branch source code matching the CANN version using the following command, replacing \$\{tag\_version\} with the branch tag name.

    ```bash
    git clone -b ${tag_version} https://gitcode.com/cann/ops-solver.git
    ```

2. Install the dependencies.

    Use a package manager (such as apt or yum) to install the preceding basic dependencies based on the system in use. If the system Python is managed by the distribution (such as Ubuntu 24.04 or Debian 12), create and activate a virtual environment in the source code root directory first; if the system lacks the `venv` module, install the distribution's `python3-venv` package first.

    ```bash
    python3 -m venv .venv
    source .venv/bin/activate
    python3 -m pip install -r requirements.txt
    ```

    For the third-party Python library list, see `requirements.txt` in the source code root directory. Run the subsequent build and sample commands in the same activated virtual environment. To install both the system build dependencies and the Python dependencies with `bash install_deps.sh`, activate the virtual environment before running the script.

> **Note**: `${arch}` indicates the CPU architecture (such as `aarch64` and `x86_64`); `${install_path}` indicates the CANN installation path, and the root user installs it in `/usr/local/Ascend` by default. Replace these two variables in the following commands with actual values.

## Environment Verification

After the CANN packages are installed, verify whether the environment and driver work properly.

- **Check the NPU device**

    ```bash
    # Run npu-smi. If the device information is displayed normally, the driver works properly
    npu-smi info
    ```

- **Check the CANN version**

    ```bash
    # View the CANN toolkit package version information (default path installation). In the CANNLab scenario, replace /usr/local with /home/developer
    cat /usr/local/Ascend/cann/${arch}-linux/ascend_toolkit_install.info
    # View the CANN ops package version information (default path installation). In the CANNLab scenario, replace /usr/local with /home/developer
    cat /usr/local/Ascend/cann/${arch}-linux/ascend_ops_install.info
    ```

## Environment Variable Configuration

Select an appropriate command as needed to make the environment variables take effect.

```bash
# Default path installation, using the root user as an example (for a non-root user, replace /usr/local with ${HOME})
source /usr/local/Ascend/cann/set_env.sh
# Specified path installation
# source ${install_path}/cann/set_env.sh
```
