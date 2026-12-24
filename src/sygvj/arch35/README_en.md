# Sygvj on A5

This directory is reserved for the Ascend 950 generalized eigensolver `sygvj`. The solver handles the generalized problem transformation and scheduling. It reads the Jacobi tolerance and sweep limit from the [shared Jacobi parameters](../../utils/jacobi/README_en.md).

Single-matrix solves always sort eigenvalues in ascending order. Call `RecordResult(residual, executedSweeps)` on the Host to record the Jacobi residual and the actual sweep count for this solve.
