# Security Statement

## Recommended Running User

For security reasons, it is not recommended to use administrator accounts such as root to execute any commands. Follow the principle of least privilege.

## File Permission Control

- You are advised to set the umask value of the running system to 0027 or higher on the host (including the host machine) and in containers, so that new folders have a default maximum permission of 750 and new files have a default maximum permission of 640.
- You are advised to take security measures such as permission control on sensitive content such as personal privacy data, commercial assets, source files, and various files saved during operator development. For example, for permission control on the installation directory of this project and on input public data files, refer to [A. Recommended Maximum Permissions for Files (Folders) in Each Scenario](#a-recommended-maximum-permissions-for-files-folders-in-each-scenario).
- During running, operators may cache operator compilation files, which are stored in the `kernel_meta_*` folder in the running directory to speed up subsequent operator invocations. You can perform permission control on the generated files as needed.
- Perform proper permission control during installation and use. For the file permission reference, see [A. Recommended Maximum Permissions for Files (Folders) in Each Scenario](#a-recommended-maximum-permissions-for-files-folders-in-each-scenario).

## Build Security Statement

When you compile and install this project from the source code, you need to compile it yourself. Some intermediate files are generated during compilation. After the compilation is complete, perform proper permission control on the intermediate files to ensure file security.

## Running Security Statement

- You are advised to write the corresponding operator invocation scripts based on the resource status of the running environment. If the operator invocation scripts do not match the resource status, for example, the space used to generate input data or benchmark computation results exceeds the memory capacity limit, or the data saved locally by the scripts exceeds the disk space, errors may occur and the process may exit unexpectedly.
- When an operator runs abnormally, it exits the process and prints error information. Locate the specific cause of the error based on the error prompt, including setting the operator to execute synchronously and viewing log files.
- ops-solver provides the aclsolver series of C APIs. Before invocation, ensure that the running environment has the matching version of the CANN software package installed, to avoid running errors caused by version mismatch.

## Public Network Address Statement

The public network address statement contained in the code of this project is as follows:

| Type | Open-Source Code Address | File Name | Public IP Address/Public URL/Domain Name/Email Address/Compressed File Address | Purpose Description |
| :------------: |:------------------------------------------------------------------------------------------:|:----------------------------------------------------------| :---------------------------------------------------------- |:-----------------------------------------|
| Dependency | Not involved | cmake/third_party/makeself-fetch.cmake | https://gitcode.com/cann-src-third-party/makeself/releases/download/release-2.5.0-patch1.0/makeself-release-2.5.0-patch1.tar.gz | Download the makeself source code from gitcode as a compilation dependency |
| Dependency | Not involved | cmake/third_party/catlass-fetch.cmake | https://raw.gitcode.com/cann/catlass/archive/refs/heads/ | Download the CATLASS source code archive (fixed commit) from gitcode as a compilation dependency |
| Dependency | Not involved | install_deps.sh | https://apt.kitware.com/keys/kitware-archive-latest.asc | Download the Kitware apt source signature public key for installing the new version of CMake |
| Dependency | Not involved | install_deps.sh | https://apt.kitware.com/ubuntu/ | Address of the Kitware apt software source for installing the new version of CMake |
| Dependency | Not involved | .gitcode/workflows/ut_action.yml | https://pypi.tuna.tsinghua.edu.cn/simple | Tsinghua PyPI mirror address; the HostUT gate installs Python test dependencies via pip |
| Dependency | Not involved | .gitcode/workflows/ops-solver_action.yml, .gitcode/workflows/ut_action.yml, .gitcode/workflows/staticcheck_action.yml | swr.cn-north-4.myhuaweicloud.com | Huawei Cloud SWR registry address; the gates pull CI container images (ci_cann, static_check) |
| Dependency | Not involved | .gitcode/workflows/smoke_action.yml | swr.cn-south-1.myhuaweicloud.com | Huawei Cloud SWR registry address; the PreSmoke gate pulls its container image (pre_smoke) |
| Dependency | Not involved | .gitcode/workflows/smoke_action.yml, .gitcode/workflows/staticcheck_action.yml | https://obs.cn-north-4.myhuaweicloud.com | Huawei Cloud OBS endpoint address; used by the gates to upload run and check logs |

---

## Vulnerability Mechanism Statement

[Vulnerability Management](https://gitcode.com/cann/community/blob/master/security/security.md)

## Appendix

### A. Recommended Maximum Permissions for Files (Folders) in Each Scenario

| Type | Linux Permission Reference Maximum |
| -------------- | ---------------  |
| User home directory | 750 (rwxr-x---) |
| Program files (including script files, library files, and so on) | 550 (r-xr-x---) |
| Program file directory | 550 (r-xr-x---) |
| Configuration file | 640 (rw-r-----) |
| Configuration file directory | 750 (rwxr-x---) |
| Log file (recording completed or archived) | 440 (r--r-----) |
| Log file (being recorded) | 640 (rw-r-----) |
| Log file directory | 750 (rwxr-x---) |
| Debug file | 640 (rw-r-----) |
| Debug file directory | 750 (rwxr-x---) |
| Temporary file directory | 750 (rwxr-x---) |
| Maintenance and upgrade file directory | 770 (rwxrwx---) |
| Service data file | 640 (rw-r-----) |
| Service data file directory | 750 (rwxr-x---) |
| Key component, private key, certificate, and ciphertext file directory | 700 (rwx------) |
| Key component, private key, certificate, and encrypted ciphertext | 600 (rw-------) |
| Encryption/decryption API and encryption/decryption script | 500 (r-x------) |
