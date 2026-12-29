# Project Directory

> Some directories or files listed in this chapter are optional, and the actually delivered artifacts prevail. Also note:
>
> - **Operator directories and source code prefixes**: a subdirectory name under `src/` represents a type of solving capability. The file name prefixes within the directory, such as `*_host.cpp` and `*_kernel.cpp`, may differ from the directory name, and the actual files in the directory prevail.
> - **Architecture subdirectories**: if `${arch_dir}` (such as `arch35` and `arch20`) exists under an operator directory, it indicates the differentiated implementation for a specific NPU architecture, and the top-level CMake selects whether to compile it based on the current `SOC_VERSION`; if the directory is missing, it usually means the current implementation has not split architecture-specific source code.
> - **Operator test projects**: CMake cases under `tests/<op>/` participate in the build only after `BUILD_TEST` is enabled and `TEST_NAMES` (semicolon-separated operator test subdirectory names) is set during project configuration. For details, see the root [CMakeLists.txt](../../../CMakeLists.txt) and [QuickStart](../../../docs/QUICKSTART_en.md).
> - **Build output directories**: `build/`, `build_out/`, and so on are usually locally generated CMake directories, which may not be provided with the source code. The local build configuration prevails.
> - To supplement operators or documents, you are welcome to refer to the [Contribution Guide](../../../CONTRIBUTING_en.md).

The full directory hierarchy of the project is described as follows:

```text
├── cmake                                               # Auxiliary CMake scripts of the project (version, packaging, third-party fetching, etc.)
│   ├── package.cmake                                   # CPack/installation package related logic (used when ENABLE_PACKAGE is enabled)
│   ├── version.cmake
│   ├── makeself.cmake
│   └── third_party                                     # Third-party tool scripts (such as makeself-fetch)
├── src                                                 # Solving operator source code directory
│   ├── CMakeLists.txt                                  # Source file collection and architecture subdirectory participation rules
│   ├── utils                                           # Common Host/Kernel-side implementations and kernel tool header files, etc.
│   └── ${op_name}                                      # Directory of a single solving capability, where ${op_name} is the lowercase directory name
│       ├── ${op}_host.cpp                              # Host side: parameter checking, task dispatching, ACL interaction, etc.
│       ├── ${op}_kernel.cpp                            # Device side: Ascend C kernel function entry (if any)
│       ├── kernel                                      # Optional, subdirectory of kernel function or submodule header files
│       │   └── ...
│       └── ${arch_dir}                                 # Optional, source code for a specific architecture, compiled or not decided by the SOC configuration
├── include                                             # External header files
│   ├── cann_ops_solver.h                               # aclSolver API declarations
│   └── cann_ops_solver_common.h                        # Common types and declarations
├── docs                                                # Project documents
│   ├── QUICKSTART.md                                   # Quick start
│   ├── api_list.md                                     # API/operator list (overview)
│   └── zh
│       ├── install
│       │   ├── quick_install.md                        # Environment deployment
│       │   └── dir_structure.md                        # This document
│       ├── ascendc_ub_primitive_alignment_arch35.md   # AscendC UB primitive alignment semantics (verified on real 950 devices)
│       └── ${api_doc}.md                               # Chinese descriptions of each API (expanding with operators)
├── scripts                                             # Auxiliary scripts (packaging, version info, checks, etc.)
│   ├── ci                                              # PR pipeline gate and smoke/UT scripts (select_ops, smoke_suite, etc.)
│   ├── package
│   └── util
├── tests                                               # Operator tests, Host regression, and shared test resources
│   ├── CMakeLists.txt                                  # Batch add_subdirectory by TEST_NAMES
│   ├── README.md                                       # Host regression list and how to run, organized by operator and shared module
│   ├── conftest.py                                     # pytest fixtures shared by Host regression
│   ├── common、utils                                   # Test infrastructure shared by samples (fixture_runner, verification and runtime tools, etc.)
│   └── ${op_name}
│       ├── CMakeLists.txt
│       ├── ${test_entry}.cpp                           # Executable test source file
│       ├── st/                                         # Declared smoke: cases.json + golden.py (migrated operators)
│       ├── ut/                                         # Host unit tests: test_host_*.py and build/fixture assets
│       ├── assets/cases/                               # Full sweep/perf case lists, copied to the binary's default data path (migrated operators)
│       ├── data                                        # Optional, legacy data generation/verification scripts (unmigrated operators)
│       └── README.md                                   # Optional, test description of this operator
├── examples                                            # Reserved example directory
├── CMakeLists.txt                                      # Project entry: ops_solver library, installation rules, optional tests, and packaging
├── CONTRIBUTING.md                                     # Contribution guide
├── COPYING-PACO                                        # GPL license text of the PACO portion of code
├── LICENSE                                             # Open-source license
├── LICENSE-PACO                                        # License statement of the PACO portion of code
├── OAT.xml                                             # Open-source audit tool (OAT) scanning policy
├── README.md                                           # Project overview
├── SECURITY.md                                         # Security statement
├── _typos.toml                                         # pre-commit spell check configuration
├── build.sh                                            # Build script (optional)
├── install_deps.sh                                     # Environment dependency installation script
├── requirements.txt                                    # Python-side test dependency list
└── ...
```

Operator directories under `src/` include `ccgels`, `ccgesv`, `cgesvdj`, `cgesvdj_batched`, `cgeqrf`, `cgetrf`, `cgetri`, `cgetri_batched`, `cgetrs`, `cheevj`, `cholesky`, `cmatinv_batched`, `cpotrf`, `cpotrf_batched`, `cpotri`, `cpotrs`, `cpotrs_batched`, `cungqr`, `cunmqr`, `sgels`, `sgesvdj`, `sgesvdj_batched`, `sgeqrf`, `sgetrf`, `sgetri`, `sgetri_batched`, `sgetrs`, `smatinv_batched`, `sorgqr`, `sormqr`, `spotrf`, `syevj`, `syevj_batched`, `sygvj`, and `xlarft`. The `utils` directory contains shared implementations.

All supported architectures share the [Jacobi parameter and result APIs](../../../src/utils/jacobi/README_en.md). On A5 (Ascend 950), [syevj](../../../src/syevj/README_en.md) solves a single FP32 symmetric matrix. The `arch35/` directories for [syevj_batched](../../../src/syevj_batched/arch35/README_en.md) and [sygvj](../../../src/sygvj/arch35/README_en.md) are reserved for future implementations.

Note: among `aclsolverSpotrf` (A2/A3 legacy), `aclsolverSpotrs`, `aclsolverSpotri`, `aclsolverSpotrfBatched`, and `aclsolverSpotrsBatched`, only the `spotrf` directory carries the A2/A3 legacy implementation, while the five real Cholesky APIs of Ascend 950 (Spotrf 950 version/Spotrs/Spotri/two Batched) are implemented by the `cholesky` directory (source code and tests share that directory); similarly, the complex `cpotrf`/`cpotrs`/`cpotri`/batched APIs are carried by their own `cpotrf`/`cpotrs`/`cpotri`/`cpotrf_batched`/`cpotrs_batched` directories.
