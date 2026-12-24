/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef REAL_LU_TEST_IMPL_H
#define REAL_LU_TEST_IMPL_H
#include "real_lu_test_common.h"

namespace
{
namespace real_lu_test
{
struct TestMode
{
    bool factor, batched, inputLu;
};

struct TestData
{
    int m, n, batch;
    bool pivot, singular;
    TestMode mode;
    SolverAdapterCaseV2 c{};
    std::vector<float> input, original, output;
    std::vector<int32_t> pivots, outPivots, info;

    TestData(TestMode current, int rows, int columns, int batches, bool usePivot, bool isSingular)
        : m(rows), n(columns), batch(batches), pivot(usePivot), singular(isSingular), mode(current)
    {
        c.base.version = SOLVER_ADAPTER_VERSION_V2;
        c.base.struct_size = sizeof(c);
        c.base.n = n;
        c.base.batch = batch;
        c.base.lda = std::max(1, m) + 8;
        c.m = m;
        c.ldc = std::max(1, n) + 8;
        c.base.a_bytes = c.base.out_bytes = static_cast<size_t>(m) * n * batch * sizeof(float);
        c.base.info_count = mode.batched ? batch : 1;
        const size_t pivCount = static_cast<size_t>(std::min(m, n)) * batch;
        c.in_ipiv_count = mode.inputLu && pivot ? pivCount : 0;
        c.out_ipiv_count = mode.factor && pivot ? pivCount : 0;
        input.resize(c.base.a_bytes / sizeof(float));
        original.resize(input.size());
        output.resize(input.size());
        pivots.resize(c.in_ipiv_count);
        outPivots.resize(c.out_ipiv_count);
        info.assign(c.base.info_count, -99);
    }
    size_t Offset(int b) const { return static_cast<size_t>(b) * m * n; }
};

inline void FillInput(TestData& t, int b)
{
    const size_t offset = t.Offset(b);
    const bool bad = t.singular && b == 0;
    for (int row = 0; row < t.m; ++row)
    {
        for (int col = 0; col < t.n; ++col)
        {
            t.input[offset + static_cast<size_t>(row) * t.n + col] =
                row == col                    ? (bad && row == 1 ? 0.0f : static_cast<float>(t.n + row + b + 2))
                : bad                         ? 0.0f
                : t.mode.inputLu && row > col ? 0.125f
                                              : 0.25f;
        }
    }
}

inline void SwapRows(std::vector<float>& matrix, size_t offset, int n, int row, int other)
{
    for (int col = 0; col < n; ++col)
    {
        std::swap(matrix[offset + static_cast<size_t>(row) * n + col],
                  matrix[offset + static_cast<size_t>(other) * n + col]);
    }
}

inline float InputLuProduct(const TestData& t, size_t offset, int row, int col)
{
    double value = 0;
    for (int k = 0; k <= std::min(row, col); ++k)
    {
        const float lower = row == k ? 1.0f : t.input[offset + static_cast<size_t>(row) * t.n + k];
        value += lower * t.input[offset + static_cast<size_t>(k) * t.n + col];
    }
    return static_cast<float>(value);
}

inline void PrepareLuOriginal(TestData& t, int b)
{
    const size_t offset = t.Offset(b);
    for (int row = 0; row < t.n; ++row)
    {
        if (t.pivot)
        {
            t.pivots[static_cast<size_t>(b) * t.n + row] = row == 0 && t.n > 1 ? 2 : row + 1;
        }
        for (int col = 0; col < t.n; ++col)
        {
            t.original[offset + static_cast<size_t>(row) * t.n + col] = InputLuProduct(t, offset, row, col);
        }
    }
    if (t.pivot && t.n > 1)
    {
        SwapRows(t.original, offset, t.n, 0, 1);
    }
}

inline void PrepareMatrix(TestData& t, int b)
{
    FillInput(t, b);
    if (t.mode.inputLu)
    {
        PrepareLuOriginal(t, b);
        return;
    }
    const size_t offset = t.Offset(b);
    if (t.pivot && t.m > 1 && !(t.singular && b == 0))
    {
        SwapRows(t.input, offset, t.n, 0, 1);
    }
    if (t.m > 0 && t.n > 0)
    {
        std::copy_n(t.input.data() + offset, static_cast<size_t>(t.m) * t.n, t.original.data() + offset);
    }
}

inline void ExecuteRepeat(Runtime& runtime, AdapterState& state, TestData& t)
{
    Require(solver_adapter_reset_v2(state.value, t.input.data(), t.c.base.a_bytes, nullptr, 0, t.pivots.data(),
                                    t.pivots.size(), nullptr, 0) == 0,
            "adapter reset failed");
    int status = -99;
    const int adapterStatus = solver_adapter_execute(state.value, &status);
    Require(adapterStatus == 0 && status == ACLSOLVER_STATUS_SUCCESS,
            "operator execution failed: adapter_status=" + std::to_string(adapterStatus) +
                ", solver_status=" + std::to_string(status));
    Require(aclrtSynchronizeStream(runtime.stream) == ACL_SUCCESS, "stream synchronization failed");
    Require(solver_adapter_readback_v2(state.value, t.output.data(), t.c.base.out_bytes, t.info.data(), t.info.size(),
                                       t.outPivots.data(), t.outPivots.size(), nullptr, 0) == 0,
            "adapter readback failed");
    for (size_t b = 0; b < t.info.size(); ++b)
    {
        Require(t.info[b] == (t.singular && b == 0 ? 2 : 0), "unexpected INFO");
    }
}

inline void CheckRepeats(Runtime& runtime, AdapterState& state, TestData& t)
{
    std::vector<float> first;
    std::vector<int32_t> firstInfo, firstPivots;
    for (int repeat = 0; repeat < 3; ++repeat)
    {
        ExecuteRepeat(runtime, state, t);
        if (repeat == 0)
        {
            first = t.output;
            firstInfo = t.info;
            firstPivots = t.outPivots;
        }
        else
        {
            Require(SameBits(first, t.output) && SameBits(firstInfo, t.info) && SameBits(firstPivots, t.outPivots),
                    "repeat execution differs bit-wise");
        }
    }
}

inline void ApplyOutputPivots(TestData& t, int b)
{
    for (int row = 0; row < std::min(t.m, t.n); ++row)
    {
        const int other = t.outPivots[static_cast<size_t>(b) * std::min(t.m, t.n) + row] - 1;
        Require(other >= row && other < t.m, "invalid one-based pivot");
        SwapRows(t.original, t.Offset(b), t.n, row, other);
    }
}

inline double OutputProduct(const TestData& t, size_t offset, int row, int col)
{
    if (t.mode.factor)
    {
        return LuProduct(t.output, offset, t.m, t.n, row, col);
    }
    double actual = 0;
    for (int k = 0; k < t.n; ++k)
    {
        actual += static_cast<double>(t.output[offset + static_cast<size_t>(row) * t.n + k]) *
                  t.original[offset + static_cast<size_t>(k) * t.n + col];
    }
    return actual;
}

inline void CheckMatrix(const TestData& t, int b)
{
    const size_t offset = t.Offset(b);
    for (int row = 0; row < t.m; ++row)
    {
        for (int col = 0; col < t.n; ++col)
        {
            const double actual = OutputProduct(t, offset, row, col);
            const double expected = t.mode.factor ? t.original[offset + static_cast<size_t>(row) * t.n + col]
                                    : row == col  ? 1
                                                  : 0;
            Require(std::isfinite(actual) && std::abs(actual - expected) <= 1.0e-4 * std::max(1.0, std::abs(expected)),
                    "basic matrix reconstruction failed");
        }
    }
}

inline void RunCase(Runtime& runtime, TestMode mode, int m, int n, int batch, bool pivot, bool singular,
                    int leadingOverride = 0)
{
    TestData t(mode, m, n, batch, pivot, singular);
    if (leadingOverride > 0)
    {
        t.c.base.lda = leadingOverride;
    }
    for (int b = 0; b < batch; ++b)
    {
        PrepareMatrix(t, b);
    }
    AdapterState state;
    Require(solver_adapter_create_v2(&t.c, runtime.handle, runtime.stream, &state.value) == 0, "adapter create failed");
    CheckRepeats(runtime, state, t);
    for (int b = 0; b < batch; ++b)
    {
        if (singular && b == 0)
        {
            continue;
        }
        if (mode.factor && pivot)
        {
            ApplyOutputPivots(t, b);
        }
        CheckMatrix(t, b);
    }
    state.Close();
}

inline void CheckInvalid(Runtime& runtime, int (*call)(aclsolverHandle_t, int*))
{
    int* info = nullptr;
    Require(aclrtMalloc(reinterpret_cast<void**>(&info), sizeof(int), ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS,
            "allocate INFO failed");
    const int status = call(runtime.handle, info);
    int actual = 0;
    const bool passed =
        status == ACLSOLVER_STATUS_INVALID_VALUE && aclrtSynchronizeStream(runtime.stream) == ACL_SUCCESS &&
        aclrtMemcpy(&actual, sizeof(actual), info, sizeof(actual), ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS &&
        actual == -1;
    aclrtFree(info);
    Require(passed, "invalid dimension status/INFO mismatch");
}

// 流守卫负向覆盖（issue #810/#811，检视 #665）：nullptr handle 与未绑定流的 handle
// 必须被入口拒绝（HANDLE_IS_NULLPTR / INVALID_VALUE），守卫先于参数校验与 SoC
// 检查；复用 InvalidOperation 的算子调用形态，info 未被触碰（守卫先于任何写回）。
// InvalidOperation 定义在本文件后段，此前置声明修复其在定义前被引用导致的编译错误
// （real-LU 家族测试此前被 950 门控跳过编译，该缺陷未曾暴露，issue #953 顺带修复）。
inline int InvalidOperation(aclsolverHandle_t handle, int* info);
inline void CheckStreamGuard(void)
{
    aclsolverHandle_t bareHandle = nullptr;
    Require(aclsolverCreate(&bareHandle) == ACLSOLVER_STATUS_SUCCESS, "create bare handle failed");
    for (aclsolverHandle_t handle : {static_cast<aclsolverHandle_t>(nullptr), bareHandle})
    {
        int info = -1;
        // InvalidOperation 返回 int（适配 CheckInvalid 的函数指针签名），此处同样按 int 接收
        const int status = InvalidOperation(handle, &info);
        const aclsolverStatus_t expected =
            handle == nullptr ? ACLSOLVER_STATUS_HANDLE_IS_NULLPTR : ACLSOLVER_STATUS_INVALID_VALUE;
        Require(status == expected && info == -1,
                std::string("stream guard rejected the call unexpectedly: status=") + std::to_string(status));
    }
    Require(aclsolverDestroy(bareHandle) == ACLSOLVER_STATUS_SUCCESS, "destroy bare handle failed");
}

}  // namespace real_lu_test
}  // namespace

namespace
{
namespace real_lu_test
{
enum class TestOperation
{
    Sgetrf,
    Sgetri,
    SgetriBatched,
    SmatinvBatched
};
constexpr TestOperation TEST_OPERATION = TestOperation::REAL_LU_TEST_OPERATION;
constexpr TestMode MODE{
    TEST_OPERATION == TestOperation::Sgetrf,
    TEST_OPERATION == TestOperation::SgetriBatched || TEST_OPERATION == TestOperation::SmatinvBatched,
    TEST_OPERATION == TestOperation::Sgetri || TEST_OPERATION == TestOperation::SgetriBatched};

inline const char* TestName()
{
    switch (TEST_OPERATION)
    {
        case TestOperation::Sgetrf:
            return "sgetrf";
        case TestOperation::Sgetri:
            return "sgetri";
        case TestOperation::SgetriBatched:
            return "sgetri_batched";
        default:
            return "smatinv_batched";
    }
}

inline int InvalidOperation(aclsolverHandle_t handle, int* info)
{
    // A runtime switch can keep references to every LU API in Debug builds.
    if constexpr (TEST_OPERATION == TestOperation::Sgetrf)
    {
        return aclsolverSgetrf(handle, -1, 2, nullptr, 1, nullptr, nullptr, info);
    }
    else if constexpr (TEST_OPERATION == TestOperation::Sgetri)
    {
        return aclsolverSgetri(handle, -1, nullptr, 1, nullptr, nullptr, 0, info);
    }
    else if constexpr (TEST_OPERATION == TestOperation::SgetriBatched)
    {
        return aclsolverSgetriBatched(handle, -1, nullptr, 1, nullptr, nullptr, 1, info, 1);
    }
    else
    {
        return aclsolverSmatinvBatched(handle, 33, nullptr, 33, nullptr, 33, info, 1);
    }
}

// 瘦板路径行间隙防护负向覆盖（issue #953）：ThinFactor(m, n) 时列装载/回写把
// (lda - m) * 4 直填 DataCopyExtParams 间隙字段，硬件按 16 位截断（对齐 sgetrs 先例），
// lda - m > 16383 会静默回绕算错；bufferSize 与 exec 必须显式拒绝并回填 INFO=-4。
inline void CheckThinGapLimit(Runtime& runtime)
{
    const int m = 16, n = 160, lda = m + 16384;
    int lwork = 0;
    Require(aclsolverSgetrf_bufferSize(runtime.handle, m, n, nullptr, lda, &lwork) == ACLSOLVER_STATUS_INVALID_VALUE,
            "bufferSize accepted thin-path leading-dimension gap over 16383");
    DeviceBuffer matrix(static_cast<size_t>(lda) * n * sizeof(float), runtime.stream);
    DeviceBuffer info(sizeof(int), runtime.stream);
    const int status = aclsolverSgetrf(runtime.handle, m, n, matrix.As<float>(), lda, nullptr, nullptr, info.As<int>());
    int actual = 0;
    Require(status == ACLSOLVER_STATUS_INVALID_VALUE && aclrtSynchronizeStream(runtime.stream) == ACL_SUCCESS &&
                aclrtMemcpy(&actual, sizeof(actual), info.value, sizeof(actual), ACL_MEMCPY_DEVICE_TO_HOST) ==
                    ACL_SUCCESS &&
                actual == -4,
            "thin-path leading-dimension gap over 16383 was not rejected");
}

// blocked 求逆行间隙防护负向覆盖（issue #954）：BlockedInverse(n) 命中时打包/回写把
// (lda/ldc - n) * 4 直填 16 位间隙字段（对齐 sgetrs 先例），超限必须显式拒绝；
// 单矩阵校验 bufferSize 与 exec（INFO 回填 -3），批量校验 exec 的 lda/ldc（-3 / -6）。
inline void CheckInverseGapLimit(Runtime& runtime)
{
    if constexpr (!MODE.batched)
    {
        const int n = 64, lda = n + 16384;
        int lwork = 0;
        Require(aclsolverSgetri_bufferSize(runtime.handle, n, nullptr, lda, &lwork) == ACLSOLVER_STATUS_INVALID_VALUE,
                "bufferSize accepted blocked inverse leading-dimension gap over 16383");
        DeviceBuffer matrix(static_cast<size_t>(lda) * n * sizeof(float), runtime.stream);
        DeviceBuffer info(sizeof(int), runtime.stream);
        const int status =
            aclsolverSgetri(runtime.handle, n, matrix.As<float>(), lda, nullptr, nullptr, 0, info.As<int>());
        int actual = 0;
        Require(status == ACLSOLVER_STATUS_INVALID_VALUE && aclrtSynchronizeStream(runtime.stream) == ACL_SUCCESS &&
                    aclrtMemcpy(&actual, sizeof(actual), info.value, sizeof(actual), ACL_MEMCPY_DEVICE_TO_HOST) ==
                        ACL_SUCCESS &&
                    actual == -3,
                "blocked inverse leading-dimension gap over 16383 was not rejected");
        return;
    }
    const int n = 64, batch = 2;
    DeviceBuffer arrayA(batch * sizeof(void*), runtime.stream), arrayC(batch * sizeof(void*), runtime.stream),
        info(batch * sizeof(int), runtime.stream);
    for (int step = 0; step < 2; ++step)
    {
        const int lda = step == 0 ? n + 16384 : n + 8;
        const int ldc = step == 0 ? n + 8 : n + 16384;
        const int expected = step == 0 ? -3 : -6;
        const int status = aclsolverSgetriBatched(runtime.handle, n, arrayA.As<const float* const>(), lda, nullptr,
                                                  arrayC.As<float* const>(), ldc, info.As<int>(), batch);
        std::vector<int32_t> actual(batch, 0);
        Require(status == ACLSOLVER_STATUS_INVALID_VALUE && aclrtSynchronizeStream(runtime.stream) == ACL_SUCCESS &&
                    aclrtMemcpy(actual.data(), actual.size() * sizeof(int32_t), info.value,
                                actual.size() * sizeof(int32_t), ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS &&
                    std::all_of(actual.begin(), actual.end(), [expected](int32_t v) { return v == expected; }),
                step == 0 ? "batched blocked inverse lda gap over 16383 was not rejected"
                          : "batched blocked inverse ldc gap over 16383 was not rejected");
    }
}

inline void RunBasicCases(Runtime& runtime)
{
    const int batch = MODE.batched ? 8 : 1;
    RunCase(runtime, MODE, MODE.factor ? 7 : 5, 5, batch, true, false);
    RunCase(runtime, MODE, 3, 3, batch, false, false);
    // n==2 且部分主元发生行交换：PrepareMatrix 预交换行 0/1 后 getrf 仍会选出 piv[0]==2，
    // 覆盖求逆按 U^-1 L^-1 P 重组的非对角元存储分支（issue #307）。
    RunCase(runtime, MODE, 2, 2, batch, true, false);
    RunCase(runtime, MODE, 3, 3, batch, true, true);
    RunCase(runtime, MODE, 0, 0, batch, true, false);
    if (MODE.batched)
    {
        RunCase(runtime, MODE, 1, 1, 1, true, false);
        RunCase(runtime, MODE, 32, 32, 8, true, false);
        RunCase(runtime, MODE, 1, 1, 0, true, false);
    }
    CheckInvalid(runtime, InvalidOperation);
    CheckStreamGuard();
    if constexpr (MODE.factor)
    {
        // 瘦板路径（m<=32 且 n>128 且 n>m）行间隙边界（issue #953）：
        // lda-m == 16383（间隙 65532 字节）恰好允许，须全量跑通；lda-m == 16384 必须拒绝。
        RunCase(runtime, MODE, 16, 160, 1, true, false, 16 + 16383);
        CheckThinGapLimit(runtime);
        // m > 8192 仅放行分块路径（issue #685）：n >= 64 的形状首次可达
        // real_lu_blocked_factor_do，用真实数值用例覆盖分块打包、主元交换、
        // 三角回写与重构残差，避免新放开的路径只有分发断言而没有数值覆盖。
        RunCase(runtime, MODE, 8193, 64, 1, true, false);
    }
    if constexpr (MODE.inputLu)
    {
        // blocked 求逆（n>32）行间隙边界（issue #954）：lda/ldc-n == 16383（间隙 65532 字节）
        // 恰好允许，须全量跑通；超限在 bufferSize（单矩阵）/exec（单矩阵与批量）显式拒绝。
        RunCase(runtime, MODE, 64, 64, MODE.batched ? 2 : 1, true, false, 64 + 16383);
        CheckInverseGapLimit(runtime);
    }
}

// 声明式冒烟（tests/<op>/st/cases.json）的批量求逆文件用例：输入为原矩阵 A
// （[batch,n,n] 行主序），inverse_residual 判据按 A[b]@Ainv[b]≈I 后向自校验，
// 因此 sgetri_batched 必须先在设备上逐 batch 做 getrf 再调用批量求逆（对齐复数
// 孪生 ComplexSolverTest::RunBatched 的口径），smatinv_batched 为直接求逆入口、
// 无需预分解。设备 API 是列主序：lda=ldc=n 紧凑打包，逐 batch 块在主机侧做
// 行主序<->列主序置换；结果写回 output/Ainv_gm.bin（同 [batch,n,n] 行主序）。
inline void RunBatchedFileCase(Runtime& runtime, int n, int batch)
{
    const std::string directory = "./tests/" + std::string(TestName()) + "/assets/data/";
    const std::vector<float> input = ReadMatrix(directory + "input/A_gm.bin", n, n * batch);
    const size_t cells = static_cast<size_t>(n) * n;
    std::vector<float> matrices(input.size());
    std::vector<float> tile(cells), flipped(cells);
    for (int b = 0; b < batch; ++b)
    {
        const size_t offset = static_cast<size_t>(b) * cells;
        tile.assign(input.begin() + offset, input.begin() + offset + cells);
        const std::vector<float> columnMajor = ColumnMajor(tile, n, n);
        std::copy_n(columnMajor.data(), cells, matrices.data() + offset);
    }
    const size_t bytes = matrices.size() * sizeof(float);
    const size_t infoBytes = static_cast<size_t>(batch) * sizeof(int);
    const size_t arrayBytes = static_cast<size_t>(batch) * sizeof(void*);
    DeviceBuffer a(bytes, runtime.stream), c(bytes, runtime.stream),
        pivots(std::max(static_cast<size_t>(n) * batch * sizeof(int), sizeof(int)), runtime.stream),
        info(infoBytes, runtime.stream), aArray(arrayBytes, runtime.stream), cArray(arrayBytes, runtime.stream);
    Require(aclrtMemcpy(a.value, bytes, matrices.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS,
            "batched file input upload failed");
    std::vector<float*> inputs(batch), outputs(batch);
    for (int b = 0; b < batch; ++b)
    {
        inputs[b] = a.As<float>() + static_cast<size_t>(b) * cells;
        outputs[b] = c.As<float>() + static_cast<size_t>(b) * cells;
    }
    Require(aclrtMemcpy(aArray.value, arrayBytes, inputs.data(), arrayBytes, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS,
            "batched file input pointer array upload failed");
    Require(aclrtMemcpy(cArray.value, arrayBytes, outputs.data(), arrayBytes, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS,
            "batched file output pointer array upload failed");
    Require(aclrtMemset(info.value, infoBytes, 0xA5, infoBytes) == ACL_SUCCESS, "batched file INFO reset failed");
    if constexpr (MODE.inputLu)
    {
        // 输入文件是原矩阵：逐 batch 先 getrf（同一 workspace/stream 串行复用），
        // 再一次性提交批量求逆，与单矩阵 RunFileCase 的契约口径一致。
        int workElements = 0;
        Require(aclsolverSgetrf_bufferSize(runtime.handle, n, n, a.As<float>(), n, &workElements) ==
                    ACLSOLVER_STATUS_SUCCESS,
                "batched file factor workspace query failed");
        DeviceBuffer workspace(std::max(static_cast<size_t>(workElements) * sizeof(float), sizeof(float)),
                               runtime.stream);
        for (int b = 0; b < batch; ++b)
        {
            Require(aclsolverSgetrf(runtime.handle, n, n, inputs[b], n, workspace.As<float>(),
                                    pivots.As<int>() + static_cast<size_t>(b) * n,
                                    info.As<int>() + b) == ACLSOLVER_STATUS_SUCCESS,
                    "batched file Sgetrf call failed");
            Require(aclrtSynchronizeStream(runtime.stream) == ACL_SUCCESS, "batched file Sgetrf sync failed");
            int factorInfo = -99;
            Require(aclrtMemcpy(&factorInfo, sizeof(factorInfo), info.As<int>() + b, sizeof(factorInfo),
                                ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS &&
                        factorInfo == 0,
                    "batched file Sgetrf reported nonzero INFO");
        }
        workspace.Close();
        Require(aclsolverSgetriBatched(runtime.handle, n, aArray.As<const float* const>(), n, pivots.As<int>(),
                                       cArray.As<float* const>(), n, info.As<int>(), batch) == ACLSOLVER_STATUS_SUCCESS,
                "batched file SgetriBatched call failed");
    }
    else
    {
        Require(
            aclsolverSmatinvBatched(runtime.handle, n, aArray.As<const float* const>(), n, cArray.As<float* const>(), n,
                                    info.As<int>(), batch) == ACLSOLVER_STATUS_SUCCESS,
            "batched file SmatinvBatched call failed");
    }
    std::vector<int> infoValues(batch, -99);
    Require(aclrtSynchronizeStream(runtime.stream) == ACL_SUCCESS, "batched file synchronization failed");
    Require(aclrtMemcpy(infoValues.data(), infoBytes, info.value, infoBytes, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS,
            "batched file INFO readback failed");
    Require(std::all_of(infoValues.begin(), infoValues.end(), [](int value) { return value == 0; }),
            "batched file operation returned nonzero INFO");
    Require(aclrtMemcpy(matrices.data(), bytes, c.value, bytes, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS,
            "batched file result readback failed");
    for (int b = 0; b < batch; ++b)
    {
        const size_t offset = static_cast<size_t>(b) * cells;
        tile.assign(matrices.begin() + offset, matrices.begin() + offset + cells);
        RowMajor(tile, flipped, n, n, n);
        std::copy_n(flipped.data(), cells, matrices.data() + offset);
    }
    cArray.Close();
    aArray.Close();
    info.Close();
    pivots.Close();
    c.Close();
    a.Close();
    std::filesystem::create_directories(directory + "output");
    WriteBinary(directory + "output/Ainv_gm.bin", matrices);
    std::cout << TestName() << " file sample PASS: actual Device result and zero INFO for every batch\n";
}

struct Arguments
{
    bool files = false;
    int m = 0, n = 0, batch = 0, device = 0;
};

inline Arguments ParseArguments(int argc, char** argv)
{
    Arguments args;
    if (MODE.batched)
    {
        const std::string usage =
            std::string("usage: ") + TestName() + "_test [device_id] | --files n batch [device_id]";
        args.files = argc > 1 && std::strcmp(argv[1], "--files") == 0;
        Require(args.files ? (argc == 4 || argc == 5) : argc <= 2, usage.c_str());
        args.n = args.files ? ParseInt(argv[2]) : 0;
        args.batch = args.files ? ParseInt(argv[3]) : 0;
        Require(!args.files || (args.n > 0 && args.batch > 0), "file-mode dimensions are invalid");
        args.device = args.files ? (argc == 5 ? ParseInt(argv[4]) : 0) : (argc == 2 ? ParseInt(argv[1]) : 0);
        return args;
    }
    args.files = argc > 1 && std::strcmp(argv[1], "--files") == 0;
    const int required = MODE.factor ? 4 : 3;
    const char* usage = MODE.factor ? "usage: sgetrf_test [device_id] | --files m n [device_id]"
                                    : "usage: sgetri_test [device_id] | --files n [device_id]";
    Require(args.files ? (argc == required || argc == required + 1) : argc <= 2, usage);
    args.m = args.files ? ParseInt(argv[2]) : 0;
    args.n = args.files ? (MODE.factor ? ParseInt(argv[3]) : args.m) : 0;
    // m > 8192 仅放行分块路径（n >= 64，issue #685），与 bufferSize/FactorArgument 口径一致。
    Require(!args.files || (args.m > 0 && args.n > 0 && args.m <= (MODE.factor ? 16384 : 4096) &&
                            (args.m <= 8192 || args.n >= 64)),
            "file-mode dimensions are invalid");
    args.device =
        args.files ? (argc == required + 1 ? ParseInt(argv[required]) : 0) : (argc == 2 ? ParseInt(argv[1]) : 0);
    return args;
}

inline void RunProgram(int argc, char** argv)
{
    const Arguments args = ParseArguments(argc, argv);
    const char* descriptorName = MODE.batched ? (MODE.inputLu ? "sgetribatched" : "smatinvbatched") : TestName();
    CheckDescriptor(descriptorName);
    Runtime runtime;
    runtime.Init(args.device);
    if (args.files)
    {
        if constexpr (MODE.batched)
        {
            RunBatchedFileCase(runtime, args.n, args.batch);
        }
        else
        {
            RunFileCase<!MODE.factor>(runtime, args.m, args.n);
        }
        return;
    }
    RunBasicCases(runtime);
    std::cout << TestName()
              << " basic tests PASS: actual output/INFO, padding input, three repeats, "
                 "empty/invalid boundary\n";
}

}  // namespace real_lu_test
}  // namespace
int main(int argc, char** argv)
{
    try
    {
        real_lu_test::RunProgram(argc, argv);
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << real_lu_test::TestName() << " basic tests FAIL: " << error.what() << '\n';
        return 1;
    }
}
#endif
