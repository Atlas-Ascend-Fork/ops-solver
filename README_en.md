# ops-solver

## 🔥Latest News

- [2026/04] The ops-solver project goes online.

## 🚀Overview

ops-solver is an advanced numerical solver operator library based on Ascend NPU chips. It provides matrix factorization, matrix inversion, eigenvalue computation, eigenvector computation, and linear system solving.

## 📌Version Compatibility

The community CANN Toolkit versions verified against this repository are as follows:

| CANN Version | Timestamp | Verification Result | Download Link |
| --- | --- | --- | --- |
| `9.0.0` | `20260422000325096` | ✅ PASS | [aarch64](https://ascend.devcloud.huaweicloud.com/artifactory/cann-run-mirror/software/legacy/20260422000325096/Ascend-cann-toolkit_9.0.0_linux-aarch64.run) / [x86_64](https://ascend.devcloud.huaweicloud.com/artifactory/cann-run-mirror/software/legacy/20260422000325096/Ascend-cann-toolkit_9.0.0_linux-x86_64.run) (reachable only from the internal mirror environment) |

Based on the actual CPU architecture, select the corresponding `.run` installation package from the directories of the preceding links. Public network users should use the [CANN official download center](https://www.hiascend.com/cann/download) in "Environment Preparation" below, and select the software package matching the product series, CPU architecture, and operating system.

## 🛠️Environment Preparation

[Environment deployment](docs/en/install/quick_install.md) is a prerequisite for experiencing the capabilities of this project. Complete the installation of the NPU driver, CANN packages, and other components first to ensure that the environment works properly.

Obtain the CANN software packages (toolkit/ops packages) from the [CANN official download center](https://www.hiascend.com/cann/download), and select the version matching the hardware based on the product series, CPU architecture, and operating system.

Host-side build dependencies (Python/GCC/CMake/pigz/patch/LAPACK) can be installed in one go by `install_deps.sh` in the repository root directory. Among them, LAPACK is required only by the `tests/complex_qr` (Ascend 950) test target. If it is missing, `find_package(LAPACK REQUIRED)` in the configure phase of the test project fails directly (issue #373).

## ⬇️Source Code Download

After the environment is ready, download the branch source code matching the CANN version using the following command, replacing \$\{tag\_version\} with the branch tag name.

> Note: If the branch source code already exists in the environment, **you can skip this step**. For example, CANNLab provides the source code corresponding to the latest commercial release of CANN by default.

```bash
git clone -b ${tag_version} https://gitcode.com/cann/ops-solver.git
```

Note: For the CANNLab cloud development environment, the source code matching the latest commercial release of CANN is provided by default. To obtain the source code of other versions, use the preceding command.

## 📖Learning Tutorials

- [Quick Start](docs/QUICKSTART_en.md): quickly experience the core basic capabilities of the project from scratch, covering source code compilation, operator invocation, development, and debugging.

## 💡Related Information

- [Directory Structure](docs/en/install/dir_structure.md)
- [API List](docs/api_list_en.md)
- Ascend 950 complex QR and least squares: [Cgeqrf](docs/en/cgeqrf.md), [Cungqr](docs/en/cungqr.md), [Cunmqr](docs/en/cunmqr.md), [CCgels](docs/en/ccgels.md); [Build and tests](tests/complex_qr/README.md).
- [Contribution Guide](CONTRIBUTING_en.md)
- [Security Statement](SECURITY_en.md)
- [License](LICENSE)
- [Third-Party Component License Statements](docs/THIRD_PARTY_en.md): includes the component list of PACO GEQRF (dual-licensed under GPL-3.0-or-later) compiled into `libops_solver.so` with the source code, and the boundary of distribution obligations
- [Affiliated SIG](https://gitcode.com/cann/community/tree/master/CANN/sigs/ops-linear-algebra)

## 🤝Contact Us

The features and documentation of this project are being continuously updated and improved. You are advised to follow the latest version.

- **Issue feedback**: submit issues through GitCode [Issues](https://gitcode.com/cann/ops-solver/issues).
- **Community interaction**: join discussions through GitCode [Discussions](https://gitcode.com/cann/ops-solver/discussions).
- **Technical column**: obtain technical articles, such as serialized tutorials and best practices, through GitCode [Wiki](https://gitcode.com/cann/ops-solver/wiki).
