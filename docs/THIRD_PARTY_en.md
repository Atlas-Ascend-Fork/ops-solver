# Third-Party Notices

This file is the third-party component license list of the ops-solver repository. It declares the non-CANN licensed components that are distributed with the source code and compiled into
the `libops_solver.so` release artifact, as well as the boundary of their obligations. When adding a new third-party component,
this list must be updated accordingly.

## Component List

| Component | Path in Repository | License | Full License Text / Statement File | Copyright Holder and Commercial Contact |
|------|-----------|--------|----------------------|------------------|
| PACO GEQRF (I/O-efficient parallel QR factorization reference implementation, adapted into this repository) | `src/cgeqrf/` (`cgeqrf_host.cpp`, `cgeqrf_kernel.cpp`, `cgeqrf_launchers.hpp`, and `kernel/*.hpp`); `tests/cgeqrf/` (`cgeqrf_test.cpp`, `CMakeLists.txt`, `data/gen_data.py`, `data/verify_result.py`) | GPL-3.0-or-later / commercial dual license (GPL-3.0-or-later by default) | `COPYING-PACO` (full GPL text) and `LICENSE-PACO` (dual license statement) in the repository root directory | Shina Guo <fs20091003@163.com>, Yuan Tang <yuantang@fudan.edu.cn> |

All remaining source code in the repository is licensed under the CANN Open Software License Agreement Version 2.0 (see
`LICENSE` in the root directory).

## Compliance Notes (Release Artifact)

The root `CMakeLists.txt` compiles all source code under `src/` (including the PACO components listed in the preceding table) into the same
`libops_solver.so` shared library. Accordingly:

- When distributing the library externally (run package/installation package), the release artifact contains compilation outputs of both CANN OSL 2.0 and
  GPL-3.0-or-later licensed components. The distributor needs to assess and fulfill the copyleft obligations of GPL-3.0
  (including the source code provision obligation) by itself. If the distribution terms of the two licenses cannot be
  simultaneously satisfied on the same binary, avoid directly mixing them in distribution;
- For closed-source/commercial distribution scenarios, obtain the PACO commercial license from the copyright holders first;
- If the preceding obligations cannot be met, possible disposal options are: splitting the PACO components into a separately built and separately
  distributed dynamic component; or replacing them with the repository's own implementation (complex_qr common path). The final choice of the disposal
  plan needs to be jointly decided by the repository maintainers and the legal team (tracked in the corresponding issue).

## Maintenance Conventions

- When touching the files listed in the preceding table, retain their original PACO dual license file headers. Do not replace them with CANN OSL headers;
- When adding third-party source code: register the path, license, and statement file in the component list, and attach the
  full license text with the commit (in the repository root directory or under docs/).
