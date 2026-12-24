# Sygvj 的 A5 计算实现

本目录为 Ascend 950 的广义特征值求解 `sygvj` 预留。广义问题的变换和计算调度由本算子负责，Jacobi 迭代的容差和扫描次数上限来自 [Jacobi 公共参数对象](../../utils/jacobi/README.md)。

单矩阵求解始终按特征值升序排列。Host 端调用 `RecordResult(residual, executedSweeps)` 记录本次 Jacobi 迭代的残差和实际扫描次数。
