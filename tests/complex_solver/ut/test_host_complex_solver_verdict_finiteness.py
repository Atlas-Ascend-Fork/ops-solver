# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""complex_solver_test 的残差判据：非有限设备输出（NaN/Inf）必须被拒绝，不得被 std::max 归约静默丢弃后判 PASS。"""

import subprocess

from common.lu_cli_program import ROOT, build_program

# LuResidual / InverseResidual 用 std::max(error, sum) 逐列归约：NaN 列因 error < NaN 恒假
# 被丢弃，全非有限的设备输出残差归零判 PASS（复数 0×Inf=NaN 还会把本可为 Inf 的列也污染
# 成 NaN；与已修的 sgeqrf SQRT01 / sorgqr / sgels / xlarft / sormqr 同族口径）。整文件包含
# 后直接调用匿名 namespace 里的纯判定函数；ACL 运行时与算子入口由 build_program 打桩。
VERDICT_HARNESS = r"""namespace
{
constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
constexpr float kInf = std::numeric_limits<float>::infinity();

// mode: 0=全 NaN 1=全 Inf 2=有限但错(×10) 3=正确的上三角输出（正对照）
void LuCase(int mode)
{
    const int m = 4, n = 4, lda = m + 3;
    std::vector<aclFloatComplex> original(static_cast<size_t>(lda) * n, aclFloatComplex{0, 0});
    for (int col = 0; col < n; ++col)
    {
        for (int row = 0; row < m && row <= col; ++row)
        {
            original[static_cast<size_t>(col) * lda + row] =
                aclFloatComplex{1.0f + 0.5f * row, -0.25f * col};
        }
    }
    std::vector<int> pivots(static_cast<size_t>(std::min(m, n)));
    for (int i = 0; i < std::min(m, n); ++i)
    {
        pivots[static_cast<size_t>(i)] = i + 1; // 恒等置换
    }
    auto lu = original;
    for (auto& z : lu)
    {
        if (mode == 0) z = aclFloatComplex{kNaN, kNaN};
        else if (mode == 1) z = aclFloatComplex{kInf, kInf};
        else if (mode == 2)
        {
            z.real *= 10.0f;
            z.imag *= 10.0f;
        }
    }
    LuResidual(original, lu, pivots, m, n, lda); // 不抛 => 判 PASS
}

// mode: 0=单 NaN 元素 1=全 Inf 对角 2=全 NaN 对角 3=有限但错(×2) 4=正确输出（正对照）
void InvCase(int mode)
{
    const int n = 4, lda = n + 3;
    std::vector<aclFloatComplex> a(static_cast<size_t>(lda) * n, aclFloatComplex{0, 0});
    std::vector<aclFloatComplex> c(static_cast<size_t>(lda) * n, aclFloatComplex{0, 0});
    for (int i = 0; i < n; ++i)
    {
        a[static_cast<size_t>(i) * lda + i] = aclFloatComplex{1, 0};
        c[static_cast<size_t>(i) * lda + i] = aclFloatComplex{1, 0};
    }
    if (mode == 0) c[0] = aclFloatComplex{kNaN, 0};
    else if (mode == 1)
        for (int i = 0; i < n; ++i) c[static_cast<size_t>(i) * lda + i] = aclFloatComplex{kInf, 0};
    else if (mode == 2)
        for (int i = 0; i < n; ++i) c[static_cast<size_t>(i) * lda + i] = aclFloatComplex{kNaN, 0};
    else if (mode == 3)
        for (int i = 0; i < n; ++i) c[static_cast<size_t>(i) * lda + i] = aclFloatComplex{2, 0};
    InverseResidual(a, c, n, lda, lda); // 不抛 => 判 PASS
}

void Expect(bool shouldReject, void (*body)(int), int mode, const char *what, int *failures)
{
    bool rejected = false;
    try
    {
        body(mode);
    }
    catch (const std::runtime_error&)
    {
        rejected = true;
    }
    if (rejected != shouldReject)
    {
        ++*failures;
        std::printf("FAILED %s: %s\n", what, shouldReject ? "应拒绝而未拒绝" : "应通过而被拒绝");
    }
}
}  // namespace

int main()
{
    int failures = 0;
    Expect(true, LuCase, 0, "LuResidual 全 NaN 设备输出", &failures);
    Expect(true, LuCase, 1, "LuResidual 全 Inf 设备输出", &failures);
    Expect(true, LuCase, 2, "LuResidual 有限但错的设备输出", &failures);
    Expect(false, LuCase, 3, "LuResidual 正确的上三角输出", &failures);
    Expect(true, InvCase, 0, "InverseResidual 单 NaN 元素的逆输出", &failures);
    Expect(true, InvCase, 1, "InverseResidual 全 Inf 对角的逆输出", &failures);
    Expect(true, InvCase, 2, "InverseResidual 全 NaN 对角的逆输出", &failures);
    Expect(true, InvCase, 3, "InverseResidual 有限但错的逆输出", &failures);
    Expect(false, InvCase, 4, "InverseResidual 正确的逆输出", &failures);
    std::printf("failures=%d\n", failures);
    return failures != 0;
}
"""

DRIVER_SOURCE = (
    "#include <cmath>\n"
    "#include <cstdio>\n"
    "#include <limits>\n"
    "#include <stdexcept>\n"
    "#include <vector>\n"
    "#define main original_complex_solver_main\n"
    + f'#include "{(ROOT / "tests/complex_solver/complex_solver_test.cpp").as_posix()}"\n'
    + "#undef main\n"
    + VERDICT_HARNESS
)


def test_verdicts_reject_nonfinite_device_output(tmp_path):
    """全 NaN / 全 Inf / 单 NaN 元素等非有限设备输出须被拒绝；有限但错的输出仍拒绝；正确输出仍通过。"""
    source = tmp_path / "verdict_finiteness.cpp"
    source.write_text(DRIVER_SOURCE, encoding="utf-8")
    binary = build_program(tmp_path, "verdict_finiteness", source)
    result = subprocess.run([str(binary)], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "failures=0" in result.stdout, result.stdout
