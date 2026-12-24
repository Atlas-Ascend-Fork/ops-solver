# Syevj 的 A5 计算实现

本目录为 Ascend 950 的单矩阵 Jacobi 特征值求解预留。[构建脚本](../../CMakeLists.txt)按目标架构选取此处的源码。后续由 `syevj_host.cpp` 负责工作区规划和任务下发，`syevj_kernel.cpp` 提供设备计算入口。

Host 端从 [Jacobi 公共参数对象](../../utils/jacobi/README.md)读取容差和扫描次数上限。特征值始终按升序排列。结果回到 Host 后，调用 `RecordResult(residual, executedSweeps)` 一起记录非对角部分的 Frobenius 范数和实际扫描次数。
