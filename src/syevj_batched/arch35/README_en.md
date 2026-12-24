# Batched Syevj on A5

This directory is reserved for `syevjBatched` on Ascend 950. Read `sortEig` from the [shared Jacobi parameters](../../utils/jacobi/README_en.md). Zero disables sorting. Any other value selects ascending eigenvalue order.

After a batched solve, call `RecordBatched()` on the Host to invalidate any previous single-matrix result. Even for a batch of one, both queries must return `ACLSOLVER_STATUS_NOT_SUPPORTED` and preserve their output values.
