# CCgesv acceptance tests

`ccgesv_test.cpp` drives the public `aclsolverDnCCgesv` / `aclsolverDnCCgesv_bufferSize` API on Ascend 950PR/950DT only.
The interface contract is documented in [CCgesv](../../docs/zh/ccgesv.md).

## Directory

```text
├── ccgesv
│   ├── CMakeLists.txt      // build file, gated on SOLVER_TEST_ARCH
│   ├── README.md           // this file
│   ├── ccgesv_test.cpp     // self-check suite and declared file entry
│   ├── ccgesv_lapack_test.cpp  // LAPACK conformance test (GoogleTest, tests/common/framework)
│   ├── ut                  // Host regression guards (test_host_*.py)
│   └── st                  // declared smoke suite (tests/common/solver_smoke)
│       ├── cases.json      // cases and accuracy declaration
│       └── golden.py       // CPU side input construction
```

## Build and run

```bash
bash build.sh --soc=ascend950 --ops=ccgesv --run
LD_LIBRARY_PATH=build:$LD_LIBRARY_PATH build/tests/ccgesv/ccgesv_test 0
```

`build.sh --run` and `scripts/ci/smoke_suite.sh` run the self-check suite after the declared file cases, so its checks
run in every smoke test of the operator.

The self-check suite takes the system LAPACK as its acceptance reference (`zgesv`, double precision, for the solution
comparison) and judges the backward residual `‖B − AX‖∞ / (‖A‖∞·‖X‖∞)` on the host. It covers:

- square systems from order 1 to 257 with one to sixteen right-hand sides; three of them are also compared with the
  LAPACK reference solution;
- a large order with one right-hand side (16384 by 1), a large right-hand-side count on a quarter-order problem
  (4096 by 128), and a count past the former 128-column limit (64 by 200);
- an ill-conditioned 64 by 64 system, a zero right-hand side, leading-dimension padding with preserved canaries;
- repeatability: the same input solved three times (200 by 3, 257 by 3 and 2048 by 8) must give bit-identical status, dinfo,
  niter, dX and dipiv on every run;
- dA and dB preservation on convergence, pivot ranges, a singular matrix (`dinfo > 0`, `niter = -3`, dX untouched);
- L and U written to dA by an unconverged solve (`niter = -5`), with a matrix whose factors differ from the input;
- empty problems (`n = 0` or `nrhs = 0`), non-finite inputs and every argument guard with its negative `dinfo`.

`ccgesv_test --case n nrhs [device_id]` runs one random case of the given size with the same checks as the suite.
Use it for sizes the suite does not cover; the usable size is bounded by the device memory available to the process.

The test program therefore depends on the system LAPACK; it links only the reference part of `tests/common/framework`
and is not registered as a framework test, because it is also the entry of the declared smoke suite.

## LAPACK conformance test

`ccgesv_lapack_test` takes the system LAPACK `CGESV` as its reference. For every case it solves the system with LAPACK
on the host, runs `aclsolverDnCCgesv` on the device and checks that `dinfo` equals the LAPACK `info`, that `dB` is not
modified, and, for a non-singular system, that `niter` is non-negative, `dA` is not modified, the solution is finite,
the pivot indices are in range and the normalized residual `‖B − AX‖∞ / (n·eps·‖A‖∞·‖X‖∞)` is below the threshold.
A singular system (`dinfo > 0`) must return `ACLSOLVER_STATUS_IRS_OUT_OF_RANGE` with `niter = -3`. The cases cover orders 1 to 64
with zero to eight right-hand sides, two singular systems and an empty problem.

The test depends on the system LAPACK and GoogleTest, like the other users of `tests/common/framework`. `build.sh --run`
runs it through the registered test list; an exit code of 0 means it passed.

## Declared smoke suite

`st/cases.json` declares three arch35 cases. The file entry `ccgesv_test --files n nrhs [device_id]` reads row-major
`A_gm.bin` and `B_gm.bin`, writes the solution `X_gm.bin` and the independently read-back device B buffer `B_gm.bin`.
The `gels_backward_residual` gate then checks the per-RHS backward residual of the square system and that B was not
modified.

```bash
python3 tests/common/solver_smoke/runner.py --op ccgesv --skip-run --soc ascend950
```

## Host regression

`ut/test_host_ccgesv_entry_guards.py` compiles the real Host translation unit against the shared ACL stub and checks
the argument guards and the refinement orchestration without a device.
