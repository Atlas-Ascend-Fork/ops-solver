# 批量 Syevj 的 A5 计算实现

本目录为 Ascend 950 的 `syevjBatched` 预留。批量求解从 [Jacobi 公共参数对象](../../utils/jacobi/README.md)读取 `sortEig`。值为零时关闭排序，非零时按特征值升序排列。

批量求解完成后，Host 端调用 `RecordBatched()` 清除上一次单矩阵结果。即使批量大小为 1，残差和扫描次数查询也应返回 `ACLSOLVER_STATUS_NOT_SUPPORTED` 并保留输出原值。
