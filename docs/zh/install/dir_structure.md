# 项目目录

> 本章罗列的部分目录或文件为可选，请以实际交付件为准。另请注意：
>
> - **算子目录与源码前缀**：`src/` 下子目录名表示一类求解能力，目录内 `*_host.cpp`、`*_kernel.cpp` 等文件名前缀可能与目录名不同，以目录内实际文件为准。
> - **架构子目录**：若某算子目录下存在 `${arch_dir}`（如 `arch35`、`arch20`），表示面向特定 NPU 架构的差异化实现，由顶层 CMake 按当前 `SOC_VERSION` 选择是否编入；若缺少该目录，通常表示当前实现未拆分架构专用源码。
> - **算子测试工程**：`tests/<op>/` 下的 CMake 用例需在配置工程时开启 `BUILD_TEST` 并设置 `TEST_NAMES`（分号分隔的算子测试子目录名）后才会参与构建，详见根目录 [CMakeLists.txt](../../../CMakeLists.txt) 与 [QuickStart](../../../docs/QUICKSTART.md)。
> - **构建输出目录**：`build/`、`build_out/` 等常为本地 CMake 生成目录，未必随源码一并提供，以本地构建配置为准。
> - 若需补充算子或文档，欢迎参考 [贡献指南](../../../CONTRIBUTING.md)。

项目全量目录层级介绍如下：

```text
├── cmake                                               # 工程辅助 CMake 脚本（版本、打包、第三方获取等）
│   ├── package.cmake                                   # CPack/安装包相关逻辑（ENABLE_PACKAGE 时使用）
│   ├── version.cmake
│   ├── makeself.cmake
│   └── third_party                                     # 第三方工具脚本（如 makeself-fetch）
├── src                                                 # 求解算子源码目录
│   ├── CMakeLists.txt                                  # 源文件收集、架构子目录参与规则
│   ├── utils                                           # Host/Kernel 侧公共实现与内核工具头文件等
│   └── ${op_name}                                      # 单个求解相关能力目录，${op_name} 为小写目录名
│       ├── ${op}_host.cpp                              # Host 侧：参数检查、任务下发、与 ACL 交互等
│       ├── ${op}_kernel.cpp                            # Device 侧：Ascend C 核函数入口（若存在）
│       ├── kernel                                      # 可选，核函数或子模块头文件子目录
│       │   └── ...
│       └── ${arch_dir}                                 # 可选，面向特定架构的源码，由 SOC 配置决定是否编译
├── include                                             # 对外头文件
│   ├── cann_ops_solver.h                               # aclSolver API 声明
│   └── cann_ops_solver_common.h                        # 公共类型与声明
├── docs                                                # 项目文档
│   ├── QUICKSTART.md                                   # 快速入门
│   ├── api_list.md                                     # 接口/算子列表（概要）
│   └── zh
│       ├── install
│       │   ├── quick_install.md                        # 环境部署
│       │   └── dir_structure.md                        # 本文档
│       ├── ascendc_ub_primitive_alignment_arch35.md   # AscendC UB 原语对齐语义（950 真机实测）
│       └── ${api_doc}.md                               # 各接口中文说明（随算子扩展）
├── scripts                                             # 辅助脚本（打包、版本信息、检查等）
│   ├── ci                                              # PR 流水线门禁与冒烟/UT 脚本（select_ops、smoke_suite 等）
│   ├── package
│   └── util
├── tests                                               # 算子测试、Host 回归及共享测试资源
│   ├── CMakeLists.txt                                  # 按 TEST_NAMES 批量 add_subdirectory
│   ├── README.md                                       # 按算子和共享模块组织的 Host 回归清单与运行方式
│   ├── conftest.py                                     # Host 回归共用的 pytest fixture
│   ├── common、utils                                   # 样例共享的测试基建（fixture_runner、验证与运行时工具等）
│   └── ${op_name}
│       ├── CMakeLists.txt
│       ├── ${test_entry}.cpp                           # 可执行测试源文件
│       ├── st/                                         # 声明式冒烟：cases.json + golden.py（已迁移算子）
│       ├── ut/                                         # Host 单元测试：test_host_*.py 及编译/夹具资产
│       ├── assets/cases/                               # 全量 sweep/perf 用例清单，随二进制复制到默认数据路径（已迁移算子）
│       ├── data                                        # 可选，旧式生成/校验数据脚本（未迁移算子）
│       └── README.md                                   # 可选，本算子测试说明
├── examples                                            # 预留示例目录
├── CMakeLists.txt                                      # 工程入口：ops_solver 库、安装规则、可选测试与打包
├── CONTRIBUTING.md                                     # 贡献指南
├── COPYING-PACO                                        # PACO 部分代码的 GPL 许可证文本
├── LICENSE                                             # 开源许可证
├── LICENSE-PACO                                        # PACO 部分代码的许可证声明
├── OAT.xml                                             # 开源审计工具（OAT）扫描策略
├── README.md                                           # 项目总览
├── SECURITY.md                                         # 安全声明
├── _typos.toml                                         # pre-commit 拼写检查配置
├── build.sh                                            # 编译脚本（可选）
├── install_deps.sh                                     # 环境依赖安装脚本
├── requirements.txt                                    # Python 侧测试依赖清单
└── ...
```

当前 `src/` 下的算子目录包括 `ccgels`、`ccgesv`、`cgesvdj`、`cgesvdj_batched`、`cgeqrf`、`cgetrf`、`cgetri`、`cgetri_batched`、`cgetrs`、`cheevj`、`cholesky`、`cmatinv_batched`、`cpotrf`、`cpotrf_batched`、`cpotri`、`cpotrs`、`cpotrs_batched`、`cungqr`、`cunmqr`、`sgels`、`sgesvdj`、`sgesvdj_batched`、`sgeqrf`、`sgetrf`、`sgetri`、`sgetri_batched`、`sgetrs`、`smatinv_batched`、`sorgqr`、`sormqr`、`spotrf`、`syevj`、`syevj_batched`、`sygvj`、`xlarft`，另有公共实现目录 `utils`（随版本迭代可能增减，以仓库实际目录为准）。

各架构共用 [Jacobi 参数管理和结果查询接口](../../../src/utils/jacobi/README.md)。A5（Ascend 950）的 [syevj](../../../src/syevj/README.md) 已支持 FP32 单矩阵求解，另预留了 [syevj_batched](../../../src/syevj_batched/arch35/README.md) 和 [sygvj](../../../src/sygvj/arch35/README.md) 的 `arch35/` 目录。

注意：`aclsolverSpotrf`（A2/A3 旧版）、`aclsolverSpotrs`、`aclsolverSpotri`、`aclsolverSpotrfBatched`、`aclsolverSpotrsBatched` 中除 `spotrf` 目录承载 A2/A3 旧版实现外，Ascend 950 的实数 Cholesky 五接口（Spotrf 950 版/Spotrs/Spotri/两 Batched）由 `cholesky` 目录实现（源码与测试共用该目录）；同理复数 `cpotrf`/`cpotrs`/`cpotri`/批量接口由 `cpotrf`/`cpotrs`/`cpotri`/`cpotrf_batched`/`cpotrs_batched` 各自目录承载。
