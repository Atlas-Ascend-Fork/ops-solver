# Syevj on A5

This directory is reserved for the Ascend 950 single-matrix Jacobi eigensolver. The [build script](../../CMakeLists.txt) selects these sources by architecture. The planned `syevj_host.cpp` will handle workspace planning and launches, with device entry points in `syevj_kernel.cpp`.

Read the tolerance and sweep limit from the [shared Jacobi parameters](../../utils/jacobi/README_en.md). Always sort eigenvalues in ascending order. When the results reach the Host, call `RecordResult(residual, executedSweeps)` to store the Frobenius norm of the off-diagonal part and the actual sweep count together.
