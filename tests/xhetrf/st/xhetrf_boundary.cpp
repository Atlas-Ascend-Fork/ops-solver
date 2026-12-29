/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <complex>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

#include <gtest/gtest.h>

#include "solver_test/device.h"

namespace
{
using namespace solver_test::device;

class XhetrfBoundary : public ::testing::Test
{
   protected:
    static void SetUpTestSuite() { session_ = std::make_unique<Session>(DeviceIdFromEnvironment()); }
    static void TearDownTestSuite() { session_.reset(); }

    void SetUp() override
    {
        UploadVector(matrix_, original_);
        UploadVector(pivots_, initialPivots_);
        UploadVector(info_, std::vector<int>{kPending});
    }

    void CheckQuery(aclsolverStatus_t expected)
    {
        size_t device = 31;
        size_t host = 47;
        const auto status =
            aclsolverDnXhetrf_bufferSize(handle_, params_, uplo_, n_, type_, a_, lda_, ipiv_, compute_, &device, &host);
        EXPECT_EQ(status, expected);
        EXPECT_EQ(device, expected == ACLSOLVER_STATUS_SUCCESS ? 0U : 31U);
        EXPECT_EQ(host, expected == ACLSOLVER_STATUS_SUCCESS ? hostBytes_ : 47U);
    }

    void CheckCall(aclsolverStatus_t expected, int expectedInfo)
    {
        const auto status = aclsolverDnXhetrf(handle_, params_, uplo_, n_, type_, a_, lda_, ipiv_, compute_, nullptr, 0,
                                              host_, hostBytes_, result_);
        session_->Synchronize();
        EXPECT_EQ(status, expected);
        EXPECT_EQ(DownloadVector<int>(info_, 1).front(), expectedInfo);
        EXPECT_EQ(DownloadVector<Complex>(matrix_, original_.size()), original_);
        EXPECT_EQ(DownloadVector<int64_t>(pivots_, initialPivots_.size()), initialPivots_);
    }

    void CheckInvalidPlan(int index, aclsolverStatus_t status = ACLSOLVER_STATUS_INVALID_VALUE)
    {
        CheckQuery(status);
        CheckCall(status, -index);
    }

    using Complex = std::complex<double>;
    static constexpr int kPending = 91;
    inline static std::unique_ptr<Session> session_;
    const std::vector<Complex> original_{{3.1, 1}, {1, 2}, {-43, 7}, {-2, 1}};
    const std::vector<int64_t> initialPivots_{73, 79};
    Buffer matrix_{original_.size() * sizeof(Complex)};
    Buffer pivots_{initialPivots_.size() * sizeof(int64_t)};
    Buffer info_{sizeof(int)};
    // The 2x2 complex FP64 path needs four matrix entries and two pivot indices.
    double workspace_[10]{};
    aclsolverHandle_t handle_ = session_->Handle();
    aclsolverParams_t params_ = nullptr;
    aclsolverFillMode_t uplo_ = ACLSOLVER_FILL_MODE_LOWER;
    aclsolverDataType_t type_ = ACLSOLVER_C_64F;
    aclsolverDataType_t compute_ = type_;
    int64_t n_ = 2;
    int64_t lda_ = 2;
    void* a_ = matrix_.Get();
    int64_t* ipiv_ = pivots_.As<int64_t>();
    void* host_ = workspace_;
    size_t hostBytes_ = sizeof(workspace_);
    int* result_ = info_.As<int>();
};

TEST_F(XhetrfBoundary, L0_EmptyNoPivot)
{
    n_ = 0;
    lda_ = 1;
    type_ = ACLSOLVER_C_32F;
    compute_ = type_;
    a_ = nullptr;
    ipiv_ = nullptr;
    host_ = nullptr;
    hostBytes_ = 0;
    CheckQuery(ACLSOLVER_STATUS_SUCCESS);
    CheckCall(ACLSOLVER_STATUS_SUCCESS, 0);
}

TEST_F(XhetrfBoundary, L1_EmptyUpperWithPivots)
{
    n_ = 0;
    lda_ = 7;
    uplo_ = ACLSOLVER_FILL_MODE_UPPER;
    host_ = nullptr;
    hostBytes_ = 0;
    CheckQuery(ACLSOLVER_STATUS_SUCCESS);
    CheckCall(ACLSOLVER_STATUS_SUCCESS, 0);
}

TEST_F(XhetrfBoundary, L2_NullHandle)
{
    handle_ = nullptr;
    CheckQuery(ACLSOLVER_STATUS_HANDLE_IS_NULLPTR);
    CheckCall(ACLSOLVER_STATUS_HANDLE_IS_NULLPTR, kPending);
}

TEST_F(XhetrfBoundary, L2_UnregisteredParams)
{
    params_ = &hostBytes_;
    CheckInvalidPlan(1);
}

TEST_F(XhetrfBoundary, L2_NegativeOrder)
{
    n_ = -1;
    CheckInvalidPlan(3);
}

TEST_F(XhetrfBoundary, L2_OrderBeyondInfoRange)
{
    n_ = static_cast<int64_t>(std::numeric_limits<int>::max()) + 1;
    lda_ = n_;
    CheckInvalidPlan(3);
}

TEST_F(XhetrfBoundary, L2_EmptyWithZeroStride)
{
    n_ = 0;
    lda_ = 0;
    CheckInvalidPlan(6);
}

TEST_F(XhetrfBoundary, L2_ShortLeadingDimension)
{
    lda_ = n_ - 1;
    CheckInvalidPlan(6);
}

TEST_F(XhetrfBoundary, L2_ColumnSpanOverflow)
{
    lda_ = std::numeric_limits<int64_t>::max();
    CheckInvalidPlan(6);
}

TEST_F(XhetrfBoundary, L2_ComputeTypeMismatch)
{
    compute_ = ACLSOLVER_C_32F;
    CheckInvalidPlan(8, ACLSOLVER_STATUS_NOT_SUPPORTED);
}

TEST_F(XhetrfBoundary, L2_RealMatrix)
{
    type_ = ACLSOLVER_R_64F;
    compute_ = type_;
    CheckInvalidPlan(4, ACLSOLVER_STATUS_NOT_SUPPORTED);
}

TEST_F(XhetrfBoundary, L2_MissingMatrix)
{
    a_ = nullptr;
    CheckQuery(ACLSOLVER_STATUS_SUCCESS);
    CheckCall(ACLSOLVER_STATUS_INVALID_VALUE, -5);
}

TEST_F(XhetrfBoundary, L2_HostPivots)
{
    int64_t hostPivots[] = {73, 79};
    ipiv_ = hostPivots;
    CheckCall(ACLSOLVER_STATUS_INVALID_VALUE, -7);
    EXPECT_EQ(hostPivots[0], 73);
    EXPECT_EQ(hostPivots[1], 79);
}

TEST_F(XhetrfBoundary, L2_OverlappingPivotArray)
{
    ipiv_ = matrix_.As<int64_t>();
    CheckCall(ACLSOLVER_STATUS_INVALID_VALUE, -7);
}

TEST_F(XhetrfBoundary, L2_InfoInsideMatrix)
{
    result_ = matrix_.As<int>();
    CheckCall(ACLSOLVER_STATUS_INVALID_VALUE, kPending);
}

TEST_F(XhetrfBoundary, L2_InfoInsidePivots)
{
    result_ = pivots_.As<int>();
    CheckCall(ACLSOLVER_STATUS_INVALID_VALUE, kPending);
}

TEST_F(XhetrfBoundary, L2_HostInfo)
{
    int hostInfo = kPending;
    result_ = &hostInfo;
    CheckCall(ACLSOLVER_STATUS_INVALID_VALUE, kPending);
    EXPECT_EQ(hostInfo, kPending);
}

TEST_F(XhetrfBoundary, L2_NullInfo)
{
    result_ = nullptr;
    CheckCall(ACLSOLVER_STATUS_INVALID_VALUE, kPending);
}

TEST_F(XhetrfBoundary, L2_AliasedWorkspaceSizes)
{
    size_t bytes = 31;
    const auto status =
        aclsolverDnXhetrf_bufferSize(handle_, params_, uplo_, n_, type_, a_, lda_, ipiv_, compute_, &bytes, &bytes);
    EXPECT_EQ(status, ACLSOLVER_STATUS_INVALID_VALUE);
    EXPECT_EQ(bytes, 31U);
}

TEST_F(XhetrfBoundary, L2_DeviceAsHostWorkspace)
{
    Buffer deviceWorkspace(hostBytes_);
    host_ = deviceWorkspace.Get();
    CheckCall(ACLSOLVER_STATUS_INVALID_VALUE, -11);
}

TEST_F(XhetrfBoundary, L2_MissingHostWorkspace)
{
    host_ = nullptr;
    CheckQuery(ACLSOLVER_STATUS_SUCCESS);
    CheckCall(ACLSOLVER_STATUS_INVALID_VALUE, -11);
}

TEST_F(XhetrfBoundary, L2_InsufficientPivotWorkspace)
{
    CheckQuery(ACLSOLVER_STATUS_SUCCESS);
    hostBytes_ = matrix_.Bytes();
    CheckCall(ACLSOLVER_STATUS_INVALID_VALUE, -12);
}
}  // namespace
