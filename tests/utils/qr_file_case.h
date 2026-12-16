/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file qr_file_case.h
 * \brief 实数 QR 族（sgeqrf/sorgqr/sormqr）声明式冒烟套件的文件模式辅助。
 *
 * 与 cgeqrf_test.cpp 的 RunPositiveCase 同构：声明式 runner 把输入按行主序写到
 * ``tests/<op>/assets/data/input/``，设备接口按列主序消费，读写两向各做一次转置。
 * 本头只提供「读行主序 → 列主序」「列主序 → 写行主序」与「行主序原样读写」的公共件，
 * 三算子的设备调用序列各自保留在自己的 *_test.cpp 里（bufferSize 查询、devInfo 硬校验、
 * 输出非有限拒绝都在调用方，与本头无耦合）。
 *
 * CLI 形态（与 cgeqrf/sgetri 等已迁套件一致的 --files 风格）：
 *   <op>_test --files <shape...> [device_id]
 * 其中 shape 由算子决定：sgeqrf 为 m n；sorgqr 为 m n k；sormqr 为 m n k side trans。
 */

#ifndef QR_FILE_CASE_H
#define QR_FILE_CASE_H

#include <cmath>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

#include "qr_test_utils.h"
#include "test_utils.h"

namespace QrFileCase
{

/// 文件模式的整数参数必须完整、无溢出且落在调用方指定区间内；不采用 atoi 的静默归零语义。
inline bool ParseInt(const char *text, int lower, int upper, int *value)
{
    if (text == nullptr || *text == '\0')
    {
        return false;
    }
    char *end = nullptr;
    const long parsed = std::strtol(text, &end, 10);
    if (end == text || *end != '\0' || parsed < lower || parsed > upper)
    {
        return false;
    }
    *value = static_cast<int>(parsed);
    return true;
}

/// 从行主序输入转换紧凑列主序矩阵，并确保尺寸计算不会溢出。
inline bool MatrixSize(int rows, int cols, size_t *elements)
{
    if (rows <= 0 || cols <= 0)
    {
        return false;
    }
    const size_t r = static_cast<size_t>(rows);
    const size_t c = static_cast<size_t>(cols);
    if (r > std::numeric_limits<size_t>::max() / c)
    {
        return false;
    }
    *elements = r * c;
    return *elements <= std::numeric_limits<size_t>::max() / sizeof(float);
}

/// 声明式 runner 的固定数据根：与 tests/common/solver_smoke/runner.py 的 _stage_data 一致。
inline std::string DataRoot(const char *op) { return std::string("./tests/") + op + "/assets/data"; }

/// 把行主序的 (rows x cols) 输入转置成列主序（与 cgeqrf 的 TransposeBetweenStorageOrders 同构）。
inline void ToColumnMajor(const std::vector<float> &rowMajor, int rows, int cols, std::vector<float> &columnMajor)
{
    columnMajor.assign(static_cast<size_t>(rows) * cols, 0.0f);
    for (int r = 0; r < rows; ++r)
    {
        for (int c = 0; c < cols; ++c)
        {
            columnMajor[static_cast<size_t>(c) * rows + r] = rowMajor[static_cast<size_t>(r) * cols + c];
        }
    }
}

/// 把列主序的 (rows x cols) 结果转置回行主序，供 compare.read_matrix 读回。
inline void ToRowMajor(const std::vector<float> &columnMajor, int rows, int cols, std::vector<float> &rowMajor)
{
    rowMajor.assign(static_cast<size_t>(rows) * cols, 0.0f);
    for (int r = 0; r < rows; ++r)
    {
        for (int c = 0; c < cols; ++c)
        {
            rowMajor[static_cast<size_t>(r) * cols + c] = columnMajor[static_cast<size_t>(c) * rows + r];
        }
    }
}

/// 读一个行主序矩阵输入文件，返回转置后的列主序缓冲；尺寸不符即失败。
inline bool ReadInputMatrix(const std::string &path, int rows, int cols, std::vector<float> &columnMajor)
{
    size_t elements = 0;
    if (!MatrixSize(rows, cols, &elements))
    {
        return false;
    }
    const size_t bytes = elements * sizeof(float);
    std::vector<float> rowMajor(static_cast<size_t>(rows) * cols, 0.0f);
    size_t actualBytes = 0;
    if (!ReadFile(path, actualBytes, rowMajor.data(), bytes) || actualBytes != bytes)
    {
        printf("  [FAIL] 读输入矩阵失败或尺寸不符: %s（期望 %zu 字节，实得 %zu）\n", path.c_str(), bytes, actualBytes);
        return false;
    }
    ToColumnMajor(rowMajor, rows, cols, columnMajor);
    return true;
}

/// 读一个行主序向量输入（tau 等一维数组），无需转置。
inline bool ReadInputVector(const std::string &path, size_t count, std::vector<float> &out)
{
    if (count == 0)
    {
        out.clear();
        return true;
    }
    const size_t bytes = count * sizeof(float);
    out.assign(count, 0.0f);
    size_t actualBytes = 0;
    if (!ReadFile(path, actualBytes, out.data(), bytes) || actualBytes != bytes)
    {
        printf("  [FAIL] 读输入向量失败或尺寸不符: %s（期望 %zu 字节，实得 %zu）\n", path.c_str(), bytes, actualBytes);
        return false;
    }
    return true;
}

/// 把列主序结果按行主序写到输出文件。
inline bool WriteOutputMatrix(const std::string &path, const std::vector<float> &columnMajor, int rows, int cols)
{
    size_t elements = 0;
    if (!MatrixSize(rows, cols, &elements))
    {
        return false;
    }
    std::vector<float> rowMajor;
    ToRowMajor(columnMajor, rows, cols, rowMajor);
    if (!WriteFile(path, rowMajor.data(), static_cast<size_t>(rows) * cols * sizeof(float)))
    {
        printf("  [FAIL] 写输出矩阵失败: %s\n", path.c_str());
        return false;
    }
    return true;
}

/// 把一维向量原样写到输出文件（tau）。
inline bool WriteOutputVector(const std::string &path, const std::vector<float> &values, size_t count)
{
    if (count == 0)
    {
        return true;
    }
    if (!WriteFile(path, values.data(), count * sizeof(float)))
    {
        printf("  [FAIL] 写输出向量失败: %s\n", path.c_str());
        return false;
    }
    return true;
}

/// 被写区域（m x n，lda padding 不算）含非有限值即拒绝：文件模式不写坏输出到 output/。
inline bool RegionFinite(const std::vector<float> &columnMajor, int rows, int cols, int lda)
{
    for (int c = 0; c < cols; ++c)
    {
        for (int r = 0; r < rows; ++r)
        {
            if (!std::isfinite(columnMajor[static_cast<size_t>(c) * lda + r]))
            {
                return false;
            }
        }
    }
    return true;
}

}  // namespace QrFileCase

#endif  // QR_FILE_CASE_H
