# SsyevjBatched

[中文](README.md) · [API and example](../../docs/en/syevj_batched.md) · [Shared Jacobi parameters](../utils/jacobi/README_en.md)

The [batched entry points](arch35/ssyevj_batched_host.cpp) compute eigenvalues and optional eigenvectors of equally sized FP32 real symmetric matrices on Ascend 950. They share [Host validation and workspace planning](../syevj/arch35/ssyevj_host.cpp) and [device kernels](../syevj/arch35/ssyevj_kernel.cpp) with [Ssyevj](../syevj/README_en.md). Selecting `syevj_batched` automatically builds `syevj`.

## Batch scheduling

For positive `n` and `batchSize`, a successful solve launches exactly one kernel on the bound stream. The workspace query uses the same plan as the solve.

- For orders 1 through 32, each vector core solves a matrix in its unified buffer (UB), then advances by the number of active cores. The workspace holds four floats per matrix.
- For orders 33 through 64 and batches of at least two matrices, the Host selects the UB kernel through order 46 with eigenvectors or 54 with eigenvalues only. It also selects the UB kernel throughout this range if the batch exceeds the number of available mixed blocks. A batch of one uses the single-matrix blocked algorithm.
- The mixed kernel processes the batch in waves on the device. Each group solves one matrix using blocked Jacobi rotations. The Host [selects the number of matrices per wave](../syevj/arch35/ssyevj_tiling_data.h) for the whole batch, plans full and partial waves separately and sets the launch `blockDim` to the larger block count. Each mixed block provides one Cube core and two vector cores. A wave of `k` matrices uses at most `k × ceil(n / 32)²` mixed blocks. The scheduler distributes each type of core independently, assigning any remainder to the first few groups.
- Each Jacobi stage waits for the slowest group. The Host uses the minimum vector and Cube core counts per group to estimate diagonal panel passes, off-diagonal block updates and optional eigenvector updates. It sums the cost across all waves and considers at most one candidate per available mixed block. Groups scale their matrices and check convergence independently. Finished groups and unassigned workers continue to participate in barriers.
- On a device with 28 mixed blocks, a batch of 12 matrices of order 320 runs in three waves of four matrices. Each matrix gets seven Cube cores and 14 vector cores. A batch of 11 matrices of order 129 has five panels per matrix and fits in one wave. The 56 vector cores form one group of six and ten groups of five. The 28 Cube cores form six groups of three and five groups of two.
- The mixed kernel normally reserves a [single-matrix workspace](../../docs/en/syevj.md) for every matrix. If the total float count would exceed `INT_MAX`, it reserves enough slots for one wave and synchronizes before reusing them. The Host performs no synchronization or readback between waves.
- Sorting assigns each eigenvalue and vector column its ascending rank, breaking ties by the original column index. Disabling sorting preserves the column indices. After successful submission, `RecordBatched()` clears any previous single-matrix result even for a batch of one.

## Tests

Run from the repository root. The device tests require [CANN, GoogleTest, LAPACK and BLAS](../../docs/en/install/quick_install.md).

```bash
python3 -m pytest -q tests/syevj_batched/ut
NPU_DEVICE_ID=0 bash build.sh --soc=ascend950 --ops=syevj_batched --run
```

The [device tests](../../tests/syevj_batched/syevj_batched_test.cpp) compare each matrix with LAPACK DSYEV using the [Ssyevj accuracy criteria](../../docs/en/syevj.md). They cover both triangles, padded column strides, both sorting settings, repeated eigenvalues and extreme scales. Batches of 257 matrices of orders 3 and 31 and 65 matrices of order 64 exercise UB reuse. A batch of 31 matrices of order 65 exercises multiple waves, a partial final wave and guard regions around all four buffers. Orders 96, 129 and 320 exercise multiple panels per worker, independent core assignments and equal waves, respectively. Additional tests cover invalid arguments, empty batches, insufficient workspace, query state and partial convergence within one batch.
