# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host 单测：lu_verify_utils.compare_and_report 的 eps 双条件比对（issue #639）。"""

import warnings

import numpy as np

from lu_verify_utils import compare_and_report


def test_identical_passes():
    x = np.arange(12, dtype=np.float32).reshape(4, 3)
    result = compare_and_report(x.copy(), x, 4, 3)
    assert result is True


def test_within_eps_passes():
    x_ref = np.ones((4, 3), dtype=np.float32)
    x = x_ref + np.float32(1e-6)  # 远小于 eps=1e-3
    result = compare_and_report(x, x_ref, 4, 3)
    assert result is True


def test_large_diff_fails():
    x_ref = np.ones((4, 3), dtype=np.float32)
    x = x_ref * 10.0  # 远超 eps
    result = compare_and_report(x, x_ref, 4, 3)
    assert result is False


def test_relative_only_within_eps():
    """abs_err > eps 但 rel_err <= eps（大数小差异）——双条件要求同时超才计入。"""
    x_ref = np.full((4, 3), 1e6, dtype=np.float32)
    x = x_ref + 100.0  # abs_err=100 > eps；rel_err=100/1e6=1e-4 < eps → 不计入
    result = compare_and_report(x, x_ref, 4, 3)
    assert result is True


def test_absolute_only_within_eps():
    """rel_err > eps 但 abs_err <= eps（单位量级解中的小元素大比例偏差）不计入。"""
    x_ref = np.ones((4, 3), dtype=np.float32)
    x_ref[3, 0] = 1e-8
    x = x_ref.copy()
    x[3, 0] = 1e-7  # 该元素 rel_err=9e-1 > eps；abs_err=9e-8 < eps → 不计入
    result = compare_and_report(x, x_ref, 4, 3)
    assert result is True


def test_mixed_partial_elements():
    """部分元素超差、部分通过——任一元素双条件超即 FAIL。"""
    x_ref = np.ones((4, 3), dtype=np.float32)
    x = x_ref.copy()
    x[0, 0] = 10.0  # 该元素 abs=9>eps 且 rel=9>eps → 超差
    x[1, 1] = 1.001  # 该元素 abs=0.001<eps → 通过
    x[2, 2] = 1e6  # abs 大但 rel = (1e6-1)/1=999999>eps → 超差
    result = compare_and_report(x, x_ref, 4, 3)
    assert result is False


def test_mixed_within_ratio():
    """部分超差但占比在容差内（error_ratio <= error_tol）——此时因全量比对应 FAIL。

    compare_and_report 无 error_tol 参数（返回 bool），全量比对任一超差即 False。
    """
    x_ref = np.ones((4, 3), dtype=np.float32)
    x = x_ref.copy()
    x[0, 0] = 2.0  # 唯一超差元素
    result = compare_and_report(x, x_ref, 4, 3)
    assert result is False


def test_zero_output_fails_for_small_magnitude_solution():
    """参考解整体量级低于 EPS（getrs 大 n 时 ‖X‖∝1/n）：全零输出必须判失败。"""
    x_ref = np.linspace(1.0e-4, 9.0e-4, 12, dtype=np.float32).reshape(4, 3)
    assert compare_and_report(x_ref, np.zeros_like(x_ref), 4, 3) is False


def test_small_magnitude_solution_tolerates_float32_rounding():
    """量级缩放后 float32 舍入量级的偏差仍通过（正向对照，避免口径收紧后误杀）。"""
    x_ref = np.linspace(1.0e-4, 9.0e-4, 12, dtype=np.float32).reshape(4, 3)
    x = (x_ref.astype(np.float64) * (1 + 2.0e-6)).astype(np.float32)
    assert compare_and_report(x_ref, x, 4, 3) is True


def test_small_magnitude_solution_rejects_same_relative_garbage():
    """相对偏差 10% 在单位量级下必败，在 1e-3 量级下同样必败。"""
    small = np.full((4, 3), 1.0e-3, dtype=np.float32)
    assert compare_and_report(small * 0.9, small, 4, 3) is False
    unit = np.ones((4, 3), dtype=np.float32)
    assert compare_and_report(unit * 0.9, unit, 4, 3) is False


def test_zero_reference_reports_no_division_warning():
    """全零参考解（零右端项）不再触发除零 RuntimeWarning：相对差无意义时打印绝对差。"""
    zero = np.zeros((4, 3), dtype=np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        assert compare_and_report(zero, zero.copy(), 4, 3) is True
        assert compare_and_report(zero, zero + 1e-2, 4, 3) is False


def test_zero_reference_complex_solution_does_not_raise():
    """复数全零参考解（零右端项 cgetrs）应走实数分母，不能因复数比较抛 TypeError。"""
    zero = np.zeros((4, 3), dtype=np.complex64)
    assert compare_and_report(zero, zero.copy(), 4, 3) is True
    assert compare_and_report(zero, zero + 1e-2, 4, 3) is False


def test_wide_dynamic_range_keeps_small_element_floor_bounded():
    """参考解含 1e15 量级元素时，1e-6 量级元素的相对误差下限不得被全局 scale 放大。"""
    x_ref = np.array([[1.0e15, 1.0e-6]], dtype=np.float64)
    x = np.array([[1.0e15, 0.5]], dtype=np.float64)
    assert compare_and_report(x_ref, x, 1, 2) is False


def test_finite_complex_solution_above_float32_magnitude():
    expected = np.array([[3e38 + 3e38j]], dtype=np.complex64)
    assert compare_and_report(expected, expected, 1, 1)
    assert not compare_and_report(expected, np.zeros_like(expected), 1, 1)


def test_systematic_deviation_above_eps_fails():
    """全体元素同向偏 0.15%（介于 EPS 与 2 倍 EPS 之间）必须判失败：EPS 被放宽 2 倍及以上时会被判过。"""
    x_ref = np.ones((4, 3), dtype=np.float32)
    x = x_ref * np.float32(1.0015)
    assert compare_and_report(x_ref, x, 4, 3) is False


def test_one_bad_element_in_a_thousand_fails():
    """1000 个元素中 1 个超差（占比 1e-3）必须判失败：失配占比上限 ERROR_TOL 放宽 10 倍及以上时会被判过。"""
    x_ref = np.ones((40, 25), dtype=np.float32)
    x = x_ref.copy()
    x[0, 0] = 2.0
    assert compare_and_report(x_ref, x, 40, 25) is False


def test_subfloor_magnitude_solution_rejects_zero_output():
    """参考解整体小于 _DENOM_FLOOR 时，相对误差仍须按参考量级计算，全零输出必败。"""
    x_ref = np.array([[1.0e-15]], dtype=np.float32)
    assert compare_and_report(x_ref, x_ref.copy(), 1, 1) is True
    assert compare_and_report(x_ref, np.zeros_like(x_ref), 1, 1) is False


def test_small_scale_solution_tolerates_ulp_noise_at_near_zero_element():
    """1e-6 量级解中近零元素的 float32 舍入噪声不得被相对项放大成假阴性。

    abs_tol 与分母下限都按同一 scale 收缩，噪声仍低于 abs_tol 时只可能通过；
    该用例固定 “小量级 + 近零元素” 的边界，防止后续把下限改成与 abs_tol 脱钩。
    """
    x_ref = np.array([[1.0e-6], [1.0e-18]], dtype=np.float32)
    x = x_ref.copy()
    x[1, 0] = np.float32(1.0e-12)
    assert compare_and_report(x_ref, x, 2, 1) is True
    # 同一量级下，全零输出仍须被拒绝
    assert compare_and_report(x_ref, np.zeros_like(x_ref), 2, 1) is False


def test_nonfinite_actual_or_reference_always_fails():
    """NaN/Inf in actual output or reference must fail without diluting under ERROR_TOL."""
    x_ref = np.ones((4, 3), dtype=np.float32)
    assert compare_and_report(x_ref, np.full_like(x_ref, np.nan), 4, 3) is False

    one_nan = x_ref.copy()
    one_nan[0, 0] = np.nan
    assert compare_and_report(x_ref, one_nan, 4, 3) is False

    c_ref = np.ones((4, 3), dtype=np.complex64)
    c_bad = c_ref.copy()
    c_bad[0, 0] = np.complex64(1.0 + np.nan * 1j)
    assert compare_and_report(c_ref, c_bad, 4, 3) is False

    big_ref = np.ones((200, 100), dtype=np.float32)
    one_inf = big_ref.copy()
    one_inf[0, 0] = np.inf
    assert compare_and_report(big_ref, one_inf, 200, 100) is False

    inf_arr = np.full((4, 3), np.inf, dtype=np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        assert compare_and_report(inf_arr, inf_arr, 4, 3) is False
        assert compare_and_report(np.full_like(x_ref, np.nan), x_ref, 4, 3) is False
