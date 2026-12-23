/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

    struct LocalJacobiRotation
    {
        float t;
        float c;
        Complex32 s;
    };

    __aicore__ inline LocalJacobiRotation ComputeLocalJacobiRotation(float app, float aqq, Complex32 apq, float absPq)
    {
        constexpr float LARGE_TAU_THRESHOLD = 0x1p63f;
        if (!(absPq > 0.0f))
        {
            return {0.0f, 1.0f, MakeComplex(0.0f, 0.0f)};
        }
        const float halfDiff = 0.5f * aqq - 0.5f * app;
        const float tau = halfDiff / absPq;
        const float signTau = tau >= 0.0f ? 1.0f : -1.0f;
        const float absTau = AbsFloat(tau);
        float t = 0.0f;
        if (absTau > LARGE_TAU_THRESHOLD)
        {
            t = (0.5f * signTau) / absTau;
        }
        else
        {
            const float denom = absTau + SqrtApprox(1.0f + tau * tau);
            t = denom > 0.0f ? signTau / denom : 0.0f;
        }
        const float cDenom = SqrtApprox(1.0f + t * t);
        const float c = cDenom > 0.0f ? 1.0f / cDenom : 1.0f;
        const float sinMag = t * c;
        const float ur = apq.real / absPq;
        const float ui = apq.imag / absPq;
        return {t, c, MakeComplex(ur * sinMag, ui * sinMag)};
    }

    __aicore__ inline bool RunJacobi(LocalTensor<float> aReal, LocalTensor<float> aImag, LocalTensor<float> vReal,
                                     LocalTensor<float> vImag, int n, bool computeVectors)
    {
        const float tolerance = CHEEVJ_REL_TOL * EstimateNorm(aReal, aImag, n);
        for (int sweep = 0; sweep < CHEEVJ_LOCAL_ITERATION_MAX_SWEEPS; ++sweep)
        {
            float maxOffDiagonal = 0.0f;
            for (int p = 0; p < n - 1; ++p)
            {
                for (int q = p + 1; q < n; ++q)
                {
                    const Complex32 apq = GetPlanarComplex(aReal, aImag, p, q, n);
                    // 缩放幅值：未缩放 ComplexAbs 在 |v|≥~1.845e19 时得 +Inf，
                    // 与 +Inf tolerance 相比触发 Inf<=Inf 假收敛（issue #1531）
                    const float absPq = ComputeComplexMagnitude(apq.real, apq.imag);
                    maxOffDiagonal = MaxFloat(maxOffDiagonal, absPq);
                    if (absPq <= tolerance || absPq <= CHEEVJ_MIN_PIVOT)
                    {
                        continue;
                    }

                    const float app = aReal.GetValue(PlanarOffset(p, p, n));
                    const float aqq = aReal.GetValue(PlanarOffset(q, q, n));
                    const LocalJacobiRotation rot = ComputeLocalJacobiRotation(app, aqq, apq, absPq);

                    ApplyMatrixRotation(aReal, aImag, n, p, q, absPq, rot.t, rot.c, rot.s);
                    if (computeVectors)
                    {
                        ApplyVectorRotation(vReal, vImag, n, p, q, rot.c, rot.s);
                    }
                }
            }
#define CHEEVJ_JACOBI_COMMON_SECTION 1
#include "cheevj_jacobi_common.inc"
#undef CHEEVJ_JACOBI_COMMON_SECTION
        }
        return false;
    }

    __aicore__ inline void SwapVectorColumns(LocalTensor<float> vReal, LocalTensor<float> vImag, int n, int colA,
                                             int colB)
    {
        for (int row = 0; row < n; ++row)
        {
            const int offsetA = PlanarOffset(row, colA, n);
            const int offsetB = PlanarOffset(row, colB, n);
            const float realA = vReal.GetValue(offsetA);
            const float imagA = vImag.GetValue(offsetA);
            vReal.SetValue(offsetA, vReal.GetValue(offsetB));
            vImag.SetValue(offsetA, vImag.GetValue(offsetB));
            vReal.SetValue(offsetB, realA);
            vImag.SetValue(offsetB, imagA);
        }
    }

    __aicore__ inline void ExtractAndSort(LocalTensor<float> aReal, LocalTensor<float> vReal, LocalTensor<float> vImag,
                                          LocalTensor<float> wLocal, int n, bool computeVectors)
    {
        for (int idx = 0; idx < n; ++idx)
        {
            wLocal.SetValue(idx, aReal.GetValue(PlanarOffset(idx, idx, n)));
        }

        for (int idx = 1; idx < n; ++idx)
        {
            const float key = wLocal.GetValue(idx);
            int insertPos = idx;
            while (insertPos > 0 && wLocal.GetValue(insertPos - 1) > key)
            {
                wLocal.SetValue(insertPos, wLocal.GetValue(insertPos - 1));
                if (computeVectors)
                {
                    SwapVectorColumns(vReal, vImag, n, insertPos, insertPos - 1);
                }
                --insertPos;
            }
            wLocal.SetValue(insertPos, key);
        }

        if (computeVectors)
        {
            OrthonormalizeRepeatedClusters(vReal, vImag, wLocal, n);
        }
    }

    __aicore__ inline void OrthonormalizeRepeatedClusters(LocalTensor<float> vReal, LocalTensor<float> vImag,
                                                          LocalTensor<float> wLocal, int n)
    {
        int start = 0;
        while (start < n)
        {
            int end = start + 1;
            while (end < n && AbsFloat(wLocal.GetValue(end) - wLocal.GetValue(start)) <= CHEEVJ_CLUSTER_TOL)
            {
                ++end;
            }
            if (end - start > 1)
            {
                OrthonormalizeCluster(vReal, vImag, n, start, end);
            }
            start = end;
        }
    }

    __aicore__ inline void OrthonormalizeCluster(LocalTensor<float> vReal, LocalTensor<float> vImag, int n, int start,
                                                 int end)
    {
        for (int col = start; col < end; ++col)
        {
            for (int prev = start; prev < col; ++prev)
            {
                Complex32 dot = ClusterDot(vReal, vImag, n, prev, col);
                ClusterAxpy(vReal, vImag, n, col, prev, dot);
            }
            NormalizeClusterColumn(vReal, vImag, n, col);
        }
    }

    __aicore__ inline Complex32 ClusterDot(LocalTensor<float> vReal, LocalTensor<float> vImag, int n, int lhsCol,
                                           int rhsCol)
    {
        float dotReal = 0.0f;
        float dotImag = 0.0f;
        for (int row = 0; row < n; ++row)
        {
            const int lhs = PlanarOffset(row, lhsCol, n);
            const int rhs = PlanarOffset(row, rhsCol, n);
            const float lhsReal = vReal.GetValue(lhs);
            const float lhsImag = vImag.GetValue(lhs);
            const float rhsReal = vReal.GetValue(rhs);
            const float rhsImag = vImag.GetValue(rhs);
            dotReal += lhsReal * rhsReal + lhsImag * rhsImag;
            dotImag += lhsReal * rhsImag - lhsImag * rhsReal;
        }
        return MakeComplex(dotReal, dotImag);
    }

    __aicore__ inline void ClusterAxpy(LocalTensor<float> vReal, LocalTensor<float> vImag, int n, int dstCol,
                                       int srcCol, Complex32 dot)
    {
        for (int row = 0; row < n; ++row)
        {
            const int src = PlanarOffset(row, srcCol, n);
            const int dst = PlanarOffset(row, dstCol, n);
            const float srcReal = vReal.GetValue(src);
            const float srcImag = vImag.GetValue(src);
            const float updateReal = srcReal * dot.real - srcImag * dot.imag;
            const float updateImag = srcReal * dot.imag + srcImag * dot.real;
            vReal.SetValue(dst, vReal.GetValue(dst) - updateReal);
            vImag.SetValue(dst, vImag.GetValue(dst) - updateImag);
        }
    }

    __aicore__ inline void NormalizeClusterColumn(LocalTensor<float> vReal, LocalTensor<float> vImag, int n, int col)
    {
        float maxAbs = 0.0f;
        for (int row = 0; row < n; ++row)
        {
            const int offset = PlanarOffset(row, col, n);
            maxAbs = MaxFloat(maxAbs, AbsFloat(vReal.GetValue(offset)));
            maxAbs = MaxFloat(maxAbs, AbsFloat(vImag.GetValue(offset)));
        }
        if (!(maxAbs > 0.0f) || !(maxAbs - maxAbs == 0.0f))
        {
            return;
        }
        float scaledNorm2 = 0.0f;
        for (int row = 0; row < n; ++row)
        {
            const int offset = PlanarOffset(row, col, n);
            const float sr = vReal.GetValue(offset) / maxAbs;
            const float si = vImag.GetValue(offset) / maxAbs;
            scaledNorm2 += sr * sr + si * si;
        }
        const float unitNorm = SqrtApprox(scaledNorm2);
        if (!(unitNorm > 0.0f))
        {
            return;
        }
        for (int row = 0; row < n; ++row)
        {
            const int offset = PlanarOffset(row, col, n);
            vReal.SetValue(offset, (vReal.GetValue(offset) / maxAbs) / unitNorm);
            vImag.SetValue(offset, (vImag.GetValue(offset) / maxAbs) / unitNorm);
        }
    }
