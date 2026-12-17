# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Run actual Solver CLIs on Host fixtures, never pretend to produce NPU output."""

import os
import runpy
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
import scipy.linalg

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests/common"))
from solver_smoke import cases as smoke_cases  # noqa: E402
from solver_smoke import compare as smoke_compare  # noqa: E402
from solver_smoke import generator as smoke_generator  # noqa: E402
from solver_smoke import runner as smoke_runner  # noqa: E402


# cgetrf 已迁到声明式框架（tests/cgetrf/st/），其后向判据回归见本文件
# test_cgetrf_* 段；求逆族（sgetri/cgetri/cgetri_batched/cmatinv_batched）同样已迁声明式
# 框架，其 A@Ainv≈I 判据回归见 test_inverse_* 段。OPERATORS 保留仍走 data/verify_result.py
# 的存量算子。
OPERATORS = ("sgetrf",)
CASES = (
    "identity",
    "valid_diagonal",
    "finite_outlier",
    "finite_large_error",
    "nan_output",
    "inf_output",
    "nan_input",
    "inf_input",
    "finite_overflow_product",
)


def make_inputs(operator):
    # Explicit finite Host fixtures, never claimed device kernel outputs.
    dtype = np.float32 if operator.startswith("s") else np.complex64
    batched = operator.endswith("batched")
    n, batch = (32, 512) if batched else (128, 1)
    a = np.repeat(np.eye(n, dtype=dtype)[np.newaxis, :, :], batch, axis=0)
    return a, a.copy(), n, batch


def apply_case(case, a, output, lu):
    if case == "valid_diagonal":
        a *= 2
        output *= 2 if lu else 0.5
    elif case == "finite_outlier":
        output[0, -1, -1] = 1.1
    elif case == "finite_large_error":
        output.fill(0)
    elif case in ("nan_output", "inf_output"):
        output[0, -1, -1] = float("nan" if case == "nan_output" else "inf")
    elif case in ("nan_input", "inf_input"):
        a[0, -1, -1] = float("nan" if case == "nan_input" else "inf")
    elif case == "finite_overflow_product":
        if lu:
            # Nonsingular A corner; deliberately invalid finite factors overflow.
            for matrix in (a, output):
                matrix[0, -1, 0] = 1e30
                matrix[0, 0, -1] = 1e30
        else:
            a[0, -1, -1] = 1e30
            output[0, -1, -1] = 1e30


def write_inputs(operator, a, output, directory):
    target = directory / "tests" / operator / "data"
    (target / "input").mkdir(parents=True)
    (target / "output").mkdir()
    a.tofile(target / "input/A_gm.bin")
    output_file = "Ainv_gm.bin" if operator.endswith("batched") else "A_gm.bin"
    output.tofile(target / "output" / output_file)
    if operator.endswith("getrf"):
        np.arange(1, a.shape[-1] + 1, dtype=np.uint32).tofile(
            target / "output/W_gm.bin"
        )


def run_comparison(operator, n, batch, directory):
    # 参数序与 #377 修正后的 verify 脚本对齐：(n, batchSize)——此前按 (batch, n)
    # 传参使两个 batched 算子的 18 个用例因 reshape 崩溃全红（issue #447）。
    arguments = (
        [str(n), str(n)]
        if operator.endswith("getrf")
        else [str(n), str(batch)]
        if operator.endswith("batched")
        else [str(n)]
    )
    script = ROOT / "tests" / operator / "data/verify_result.py"
    # cgetri 的数据定位已对齐全仓 cwd 相对路径契约（issue #448），不再需要
    # 按 __file__ 特例拷贝整套模块到临时目录。
    command = [sys.executable, str(script), *arguments]
    return subprocess.run(
        command,
        cwd=directory,
        env=dict(os.environ, OPENBLAS_NUM_THREADS="1"),
        capture_output=True,
        text=True,
        check=False,
    )


# ---------------------------------------------------------------------------
# 求逆族（sgetri/cgetri/cgetri_batched/cmatinv_batched）的 A@Ainv≈I 判据已迁入声明式
# 冒烟框架，旧 data/verify_result.py 随之删除。下面的回归直接跑在公共
# ``solver_smoke.compare.inverse_residual`` 上：判据与存量
# ``verify_utils.verify_inverse`` / ``verify_batched_inverse`` 同源（乘积加宽后回落存储
# dtype、单位阵参考、非有限与整块全零硬失败、isclose(rtol=5e-3, atol=5e-3) +
# mismatch_rate=1e-4），因此这些存量防护逐条对应迁移前的用例。
# ---------------------------------------------------------------------------
INVERSE_ACCURACY = {"rtol": 5e-3, "atol": 5e-3, "mismatch_rate": 1e-4}


def inverse_verdict(output, a, **overrides):
    """Run the declared inverse gate with the legacy thresholds; ``(passed, detail)``."""
    accuracy = {**INVERSE_ACCURACY, **overrides}
    return smoke_compare.inverse_residual(
        np.asarray(output),
        np.asarray(a),
        accuracy["rtol"],
        accuracy["atol"],
        accuracy["mismatch_rate"],
    )


def test_exact_batched_inverse_with_cancellation():
    """8192 阶近奇异整系数矩阵的精确逆：乘积逐位为 I，零容差预算也必须判过。"""
    n = 8192
    a = np.array([[[n, n - 1], [n + 1, n]]], dtype=np.complex64)
    inverse = np.array([[[n, 1 - n], [-1 - n, n]]], dtype=np.complex64)
    passed, detail = inverse_verdict(inverse, a, mismatch_rate=0.0)
    assert passed, detail
    assert detail["mismatch_rate"] == 0.0, detail


@pytest.mark.parametrize("missing_inverse", (False, True))
def test_batched_inverse_cannot_hide_zero_slot(missing_inverse):
    """整块全零的逆输出必须硬失败：10000 个 batch 里坏 1 个只占 1e-4 量级，
    不计入占比预算（issue #703）；全 1 的正常批量则判过。"""
    batch = 10_000
    a = np.ones((batch, 1, 1), dtype=np.complex64)
    output = a.copy()
    if missing_inverse:
        output[-1] = 0
    passed, detail = inverse_verdict(output, a)
    assert passed is not missing_inverse, detail
    if missing_inverse:
        assert detail["zero_output_batch"] == batch - 1, detail
        assert "zero inverse output" in detail["reason"], detail


def test_inverse_rejects_nonfinite_input_or_output():
    """非有限的输入或输出直接判负，不落进 isclose 的 equal_nan 语义。"""
    a = np.eye(4, dtype=np.complex64)
    for bad in (float("nan"), float("inf")):
        for field in ("input", "output"):
            source = a.copy()
            output = a.copy()
            (source if field == "input" else output)[0, 0] = bad
            passed, detail = inverse_verdict(output, source, mismatch_rate=0.0)
            assert not passed, (bad, field, detail)
            assert detail["reason"] == "non-finite input or inverse output", detail


def test_inverse_rejects_vector_operands():
    """向量操作数按判负拒绝，不得在 shape[-2] 处以 IndexError 崩掉。"""
    v = np.ones(4, dtype=np.complex64)
    passed, detail = inverse_verdict(v, v, mismatch_rate=0.0)
    assert not passed, detail
    assert (
        detail["reason"] == "the inverse product needs matrix operands, not vectors"
    ), detail


def test_inverse_overflowing_product_is_a_hard_failure():
    """乘积溢出成 inf 时硬失败：它发生在加宽累加回落存储 dtype 之后，
    与 mismatch_rate 预算无关。"""
    a = np.eye(4, dtype=np.complex64)
    output = a.copy()
    a[0, 0] = 1e30
    output[0, 0] = 1e30
    passed, detail = inverse_verdict(output, a, mismatch_rate=1.0)
    assert not passed, detail
    assert detail["non_finite_product_batch"] == 0, detail
    assert detail["reason"] == "non-finite inverse product", detail


def test_inverse_offdiagonal_leak_fails_on_zero_reference():
    """单位阵参考的非对角位置为 0：循环移位矩阵每行一个 1 全部落在非对角，
    偏差 1 远超 atol=5e-3，必须整体判负（对应旧 absdiff 明细路径）。"""
    n = 32
    a = np.eye(n, dtype=np.complex64)
    rows = np.arange(n)
    output = np.zeros((n, n), dtype=np.complex64)
    output[rows, (rows + 1) % n] = 1
    passed, detail = inverse_verdict(output, a)
    assert not passed, detail
    assert detail["mismatch_rate"] > INVERSE_ACCURACY["mismatch_rate"], detail


def test_inverse_shape_and_squareness_are_rejected():
    """输入与逆输出形状不一致、或矩阵非方阵时按失败上报而非抛错。"""
    a = np.eye(3, dtype=np.complex64)
    passed, detail = inverse_verdict(np.eye(4, dtype=np.complex64), a)
    assert not passed and "shapes differ" in detail["reason"], detail
    tall = np.ones((4, 3), dtype=np.complex64)
    passed, detail = inverse_verdict(tall, tall)
    assert not passed and "square" in detail["reason"], detail


@pytest.mark.parametrize(
    "operator", ("cgetri", "cgetri_batched", "cmatinv_batched", "sgetri")
)
def test_declared_inverse_accuracy_matches_the_legacy_thresholds(operator):
    """求逆族声明解析出的阈值必须与存量 verify_utils 常量逐位相同（5e-3/5e-3/1e-4）。"""
    suite = smoke_cases.load(ROOT / "tests" / operator)
    assert suite.accuracy["strategy"] == "inverse_residual"
    for case in suite.cases:
        for name, operand in case["outputs"].items():
            resolved = smoke_cases.resolve_accuracy(
                suite.accuracy,
                case.get("accuracy") or {},
                operand,
                operand["dtype"],
                f"{operator}/{case['name']}.{name}",
            )
            assert resolved["rtol"] == INVERSE_ACCURACY["rtol"], resolved
            assert resolved["atol"] == INVERSE_ACCURACY["atol"], resolved
            assert resolved["mismatch_rate"] == INVERSE_ACCURACY["mismatch_rate"], (
                resolved
            )


@pytest.mark.parametrize(
    "operator,n,batch", (("cgetri_batched", 48, 2), ("cmatinv_batched", 3, 2))
)
def test_batched_declared_case_compares_through_runner(tmp_path, operator, n, batch):
    """一次 compare_cli_case 走通批量声明：真实逆判过，全零输出判败。"""
    suite = smoke_cases.load(ROOT / "tests" / operator)
    case = next(item for item in suite.cases if item["n"] == n)
    case = dict(case, batchSize=batch)
    golden = smoke_generator.load_golden(ROOT / "tests" / operator)
    data = tmp_path / "tests" / operator / "assets" / "data"
    original = golden.gen_inputs(case, np.random.default_rng(0))["A"]
    smoke_generator.write_matrix(data / "input" / "A_gm.bin", original, "complex64")
    inverse = np.stack(
        [np.linalg.inv(block).astype(np.complex64) for block in original]
    )
    smoke_generator.write_matrix(data / "output" / "Ainv_gm.bin", inverse, "complex64")
    results = smoke_runner.compare_cli_case(
        operator, case, data, case["outputs"], suite
    )
    assert [item["passed"] for item in results] == [True], results
    smoke_generator.write_matrix(
        data / "output" / "Ainv_gm.bin", np.zeros_like(inverse), "complex64"
    )
    results = smoke_runner.compare_cli_case(
        operator, case, data, case["outputs"], suite
    )
    assert [item["passed"] for item in results] == [False], results


@pytest.mark.parametrize("operator", OPERATORS)
@pytest.mark.parametrize("case", CASES)
def test_nonfinite_accuracy_is_not_a_tolerated_error(operator, case, tmp_path):
    a, output, n, batch = make_inputs(operator)
    apply_case(case, a, output, operator.endswith("getrf"))
    write_inputs(operator, a, output, tmp_path)
    run = run_comparison(operator, n, batch, tmp_path)
    # Preserve the existing 1e-4 finite mismatch allowance and rejection.
    valid = case in ("identity", "valid_diagonal", "finite_outlier")
    expected = 0 if valid else 1
    assert run.returncode == expected, run.stdout + run.stderr
    assert ("[Success]" if valid else "[Failed]") in run.stdout + run.stderr


# cgeqrf 已迁到声明式框架（tests/cgeqrf/st/）：QR 三判据（DQRT01 残差 / 重构 / 正交性）
# 的回归改跑公共 solver_smoke.compare.qr_residual，不再经由已删除的 data/verify_result.py。
# 声明缺省（cases.DEFAULT_ACCURACY）即 legacy verify 的常量表。
CGEQRF_DEFAULTS = smoke_cases.DEFAULT_ACCURACY["complex64"]["qr_residual"]


def qr_verdict(a, factor, tau, **overrides):
    """Run the declared qr_residual gate on the legacy fixture layout."""
    accuracy = {"strategy": "qr_residual", **overrides}
    return smoke_compare.qr_residual(
        np.asarray(factor, dtype=np.complex64),
        np.asarray(tau, dtype=np.complex64),
        np.asarray(a, dtype=np.complex64),
        accuracy,
    )


@pytest.mark.parametrize("sign", (1, -1))
@pytest.mark.parametrize("steps", (0, 1, 32, 64))
def test_qr_ulp_hard_limit_keeps_a_finite_bound(sign, steps):
    """Use controlled finite QR fixtures; no device output is produced by this test."""
    n = 16
    maximum = np.float32(np.finfo(np.float32).max * sign)
    a = np.eye(n, dtype=np.complex64) * maximum
    factor = a.copy()
    changed = maximum
    for _ in range(steps):
        changed = np.nextafter(changed, np.float32(0))
    factor[0, 0] = changed
    # Q is exactly the identity (zero tau); A has condition number one.
    passed, detail = qr_verdict(a, factor, np.zeros(n, dtype=np.complex64))
    valid = steps <= 32
    assert passed is valid, detail
    assert detail["reconstruction_passed"] is valid, detail


@pytest.mark.parametrize(
    ("value", "expected"),
    (
        (np.finfo(np.float32).max, np.ldexp(1.0, 104)),
        (-np.finfo(np.float32).max, np.ldexp(1.0, 104)),
        (1.0, np.ldexp(1.0, -23)),
        (-1.0, np.ldexp(1.0, -23)),
        (0.0, np.ldexp(1.0, -149)),
    ),
)
def test_qr_ulp_spacing_matches_float32_grid(value, expected):
    assert float(smoke_compare._ulp(value, np.float32)) == float(expected)


# getrs 冒烟判据已迁到声明式框架（tests/{sgetrs,cgetrs}/st/cases.json 的 accuracy：
# relative, rtol=1e-3, mismatch_rate=1e-4）。存量脚本的回归防护等价地跑在声明式
# golden 与公共 compare 模块上，不再经由已删除的 data/verify_result.py。
GETRS_GOLDEN = {
    operator: ROOT / "tests" / operator / "st" / "golden.py"
    for operator in ("sgetrs", "cgetrs")
}


def getrs_golden(operator):
    """Import the operator's declared golden module without a subprocess."""
    return runpy.run_path(str(GETRS_GOLDEN[operator]))


def getrs_suite(operator):
    """The declared suite and its single case (trans sweep in one binary run)."""
    suite = smoke_cases.load(ROOT / "tests" / operator)
    return suite, suite.cases[0]


def getrs_verdict(gm, std):
    """Run the declared getrs relative accuracy gate (no triangle)."""
    return smoke_compare.relative_compare(
        np.asarray(gm), np.asarray(std), None, 1e-3, 1e-4, False
    )


@pytest.mark.parametrize("operator", ("sgetrs", "cgetrs"))
def test_getrs_golden_inputs_and_trans_references_are_finite(operator):
    """Declared gen_inputs/golden reproduce finite LU inputs and every trans reference."""
    module = getrs_golden(operator)
    suite, case = getrs_suite(operator)
    arrays = module["gen_inputs"](case, np.random.default_rng(0))
    assert set(arrays) == set(case["inputs"])
    dtype = np.float32 if operator == "sgetrs" else np.complex64
    n = case["n"]
    assert arrays["A"].shape == (n, n) and arrays["A"].dtype == dtype
    assert arrays["B"].shape == (n, case["nrhs"])
    # 1-based LAPACK pivot contract, every entry in [i+1, n]
    piv = arrays["W"]
    assert piv.dtype == np.int32
    assert np.all(piv >= np.arange(1, n + 1)) and np.all(piv <= n)
    references = module["golden"](case, arrays)
    declared = {o["golden"] for o in case["outputs"].values()}
    assert declared <= set(references)
    assert len(references) == len(module["TRANS_LIST"])
    for name, reference in references.items():
        assert reference.dtype == dtype
        assert np.isfinite(reference).all(), name
    assert suite.accuracy["strategy"] == "relative"
    assert suite.accuracy["rtol"] == 1e-3
    assert suite.accuracy["mismatch_rate"] == 1e-4


@pytest.mark.parametrize("operator", ("sgetrs", "cgetrs"))
def test_getrs_golden_references_satisfy_the_transposed_equations(operator):
    """Each declared reference solves A·X=B / A^T·X=B / A^H·X=B from the LU factors."""
    module = getrs_golden(operator)
    _, case = getrs_suite(operator)
    arrays = module["gen_inputs"](case, np.random.default_rng(0))
    references = module["golden"](case, arrays)
    dtype = np.float64 if operator == "sgetrs" else np.complex128
    lu = arrays["A"].astype(dtype)
    b = arrays["B"].astype(dtype)
    piv = arrays["W"].astype(np.int64) - 1
    for trans, name in zip(module["TRANS_LIST"], sorted(references)):
        expected = scipy.linalg.lu_solve((lu, piv), b, trans=trans)
        np.testing.assert_allclose(references[name], expected, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("field", ("gm", "std"))
@pytest.mark.parametrize("bad", (float("nan"), float("inf"), float("-inf")))
def test_getrs_nonfinite_output_or_reference_is_rejected(field, bad):
    reference = np.ones((4, 4), dtype=np.float32)
    arrays = {"gm": reference.copy(), "std": reference.copy()}
    arrays[field][0, 0] = bad
    passed, detail = getrs_verdict(arrays["gm"], arrays["std"])
    assert not passed, detail
    assert not detail["finite"], detail


@pytest.mark.parametrize(
    "case", ("identity", "small_error", "large_error", "all_zero_output")
)
def test_getrs_finite_reference_preserves_accuracy_verdict(case):
    std = np.ones((4, 4), dtype=np.complex64) * (2 + 1j)
    gm = std.copy()
    if case == "small_error":
        gm[0, 0] += 5e-4
    elif case == "large_error":
        gm[0, 0] += 0.1 * np.max(np.abs(std))
    elif case == "all_zero_output":
        gm.fill(0)
    passed, detail = getrs_verdict(gm, std)
    assert passed == (case in ("identity", "small_error")), detail
    if not passed:
        assert detail["mismatch_rate"] > 1e-4 or "reference" in detail.get("reason", "")


def test_getrs_zero_reference_cannot_pass_with_zero_output():
    """An all-zero reference must not validate an all-zero device output."""
    passed, detail = getrs_verdict(
        np.zeros((4, 4), np.float32), np.zeros((4, 4), np.float32)
    )
    assert not passed
    assert detail["reason"] == "reference is all zero"


@pytest.mark.parametrize("operator", ("sgetrs", "cgetrs"))
def test_getrs_existing_finite_mismatch_fraction_is_preserved(operator):
    """A single outlier inside the declared 1e-4 budget still passes."""
    dtype = np.float32 if operator == "sgetrs" else np.complex64
    std = np.ones((128, 128), dtype=dtype)
    gm = std.copy()
    gm[0, 0] += 0.1
    assert getrs_verdict(gm, std)[0]
    # Two full rows exceed the mismatch budget on the same matrix.
    gm = std.copy()
    gm[:2, :] += 0.1
    assert not getrs_verdict(gm, std)[0]


@pytest.mark.parametrize("bad", (float("nan"), float("inf")))
def test_getrs_nonfinite_solution_is_not_diluted_by_mismatch_fraction(bad):
    std = np.ones((128, 128), dtype=np.float32)
    gm = std.copy()
    gm[0, 0] = bad
    passed, detail = getrs_verdict(gm, std)
    assert not passed
    assert not detail["finite"]


# cgetrf 冒烟判据已迁到声明式框架（tests/cgetrf/st/cases.json 的 accuracy：
# lu_residual, rtol=1e-3, mismatch_rate=1e-4；主元另走 pivot 范围判据）。存量
# verify 的回归防护等价地跑在公共 compare 模块上，不再经由已删除的
# data/verify_result.py。
CGETRF_GOLDEN = ROOT / "tests" / "cgetrf" / "st" / "golden.py"
CGETRF_ACCURACY = {
    "strategy": "lu_residual",
    "rtol": 1e-3,
    "mismatch_rate": 1e-4,
}


def cgetrf_module():
    """Import the declared cgetrf golden module without a subprocess."""
    return runpy.run_path(str(CGETRF_GOLDEN))


def cgetrf_suite():
    """The declared cgetrf suite and its first (square) case."""
    suite = smoke_cases.load(ROOT / "tests" / "cgetrf")
    return suite, suite.cases[0]


def cgetrf_verdict(factors, pivots, original):
    """Run the declared cgetrf backward gate; returns ``(passed, detail)``."""
    return smoke_compare.lu_residual(
        np.asarray(factors),
        np.asarray(pivots),
        np.asarray(original),
        CGETRF_ACCURACY["rtol"],
        CGETRF_ACCURACY["mismatch_rate"],
    )


def test_cgetrf_golden_inputs_reproduce_the_legacy_construction():
    """声明 gen_inputs 逐字节复现旧 gen_data 的 seed=149 整数矩阵构造。"""
    module = cgetrf_module()
    suite, case = cgetrf_suite()
    arrays = module["gen_inputs"](case, np.random.default_rng(0))
    assert set(arrays) == set(case["inputs"])
    matrix = arrays["A"]
    assert matrix.shape == (case["m"], case["n"]) and matrix.dtype == np.complex64
    assert np.isfinite(matrix).all()
    reference = (
        np.random.RandomState(module["LEGACY_SEED"])
        .randint(1, 11, size=(case["m"], case["n"] * 2))
        .astype(np.float32)
        .view(np.complex64)
    )
    assert matrix.tobytes() == reference.tobytes()
    # 分解类算子不产出 CPU golden 参考；声明的判据全部是后向的
    assert module["golden"](case, arrays) == {}
    assert all("golden" not in operand for operand in case["outputs"].values())
    assert suite.accuracy["strategy"] == "lu_residual"
    assert suite.accuracy["rtol"] == 1e-3
    assert suite.accuracy["mismatch_rate"] == 1e-4


def test_cgetrf_exact_factorization_passes_backward_and_pivot_gates():
    """scipy 重建的 LU 精确通过后向判据；1-based 主元通过范围判据（含矩形）。"""
    module = cgetrf_module()
    suite, case = cgetrf_suite()
    case = dict(case, m=6, n=4, t=4)  # 矩形：主元只有 min(m, n) 项
    original = module["gen_inputs"](case, np.random.default_rng(0))["A"]
    packed, pivots = scipy.linalg.lu_factor(original.astype(np.complex128))
    # scipy 返回 0-based ipiv；LAPACK/设备契约与存量 verify 均为 1-based。
    pivots = (pivots + 1).astype(np.int32)
    passed, detail = cgetrf_verdict(packed.astype(np.complex64), pivots, original)
    assert passed, detail
    range_passed, range_detail = smoke_compare.pivot_range(pivots, original)
    assert range_passed, range_detail
    assert range_detail["pivots_valid"] and range_detail["invalid_pivot_count"] == 0


@pytest.mark.parametrize("field", ("factor", "original"))
@pytest.mark.parametrize("bad", (float("nan"), float("inf")))
def test_cgetrf_nonfinite_factor_or_input_is_rejected(field, bad):
    """非有限输入/因子不是可容忍误差：finite 门必须为 False。"""
    n = 4
    original = np.eye(n, dtype=np.complex64)
    factors = original.copy()
    pivots = np.arange(1, n + 1, dtype=np.int32)
    target = factors if field == "factor" else original
    target[0, 0] = bad
    passed, detail = cgetrf_verdict(factors, pivots, original)
    assert not passed, detail
    assert not detail["finite"], detail


def test_cgetrf_zero_reference_mismatch_reports_absolute_error():
    """cgetrf 对零参考元素的失配不得产生 inf 或 RuntimeWarning（#703）。

    单位阵的非对角位置参考为 0；注入 U 的首行非对角元素，使乘积在 127 个
    零参考位置同时失配——这些位置退化为绝对误差比较，明细里的 max_ratio
    必须保持有限。
    """
    n = 128
    original = np.eye(n, dtype=np.complex64)
    factors = original.copy()
    factors[0, 1:] = 0.5
    pivots = np.arange(1, n + 1, dtype=np.int32)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        passed, detail = cgetrf_verdict(factors, pivots, original)
    assert not passed
    assert np.isfinite(detail["max_ratio"]), detail
    assert detail["mismatch_rate"] > 1e-4


def test_cgetrf_existing_finite_mismatch_fraction_is_preserved():
    """单元素失配仍在存量 1e-4 占比预算内；超预算必须照旧判败。"""
    n = 128
    original = 2 * np.eye(n, dtype=np.complex64)
    pivots = np.arange(1, n + 1, dtype=np.int32)
    factors = original.copy()
    factors[0, 0] += 0.5
    passed, detail = cgetrf_verdict(factors, pivots, original)
    assert passed, detail
    assert 0 < detail["mismatch_rate"] <= 1e-4
    factors[0, 1:] += 0.5
    assert not cgetrf_verdict(factors, pivots, original)[0]


def test_cgetrf_overflowing_lu_product_is_a_hard_failure():
    """存储 dtype 下溢出的 L·U 必须硬失败：NaN 的 ratio>rtol 恒 False，不能被占比预算吞掉。"""
    n = 4
    original = np.eye(n, dtype=np.complex64)
    factors = original.copy()
    factors[-1, 0] = 1e30  # 严格下三角
    factors[0, -1] = 1e30  # U 首行；乘积出现 1e60 → complex64 inf
    pivots = np.arange(1, n + 1, dtype=np.int32)
    passed, detail = cgetrf_verdict(factors, pivots, original)
    assert not passed
    assert detail["reason"] == "non-finite LU product"


def test_cgetrf_invalid_pivot_reports_first_offending_index():
    """越界主元必须判败并指出首个违规下标（#459/#601 口径）。"""
    n = 4
    original = np.eye(n, dtype=np.complex64)
    pivots = np.arange(1, n + 1, dtype=np.int32)
    pivots[2] = 1
    expected = "invalid pivot at index 2: 1, expected [3, 4]"
    passed, detail = cgetrf_verdict(original, pivots, original)
    assert not passed
    assert detail["pivots_valid"] is False
    assert detail["reason"] == expected
    passed, detail = smoke_compare.pivot_range(pivots, original)
    assert not passed
    assert detail["invalid_pivot_count"] == 1
    assert detail["reason"] == expected


def test_cgetrf_declared_outputs_compare_through_runner(tmp_path):
    """一次 compare_cli_case 覆盖 LU（后向）与 W（主元范围）双声明。"""
    module = cgetrf_module()
    suite, case = cgetrf_suite()
    case = dict(case, m=4, n=4, t=4)
    data = tmp_path / "tests" / "cgetrf" / "assets" / "data"
    original = module["gen_inputs"](case, np.random.default_rng(0))["A"]
    smoke_generator.write_matrix(data / "input" / "A_gm.bin", original, "complex64")
    packed, pivots = scipy.linalg.lu_factor(original.astype(np.complex128))
    pivots = (pivots + 1).astype(np.int32)  # LAPACK 1-based 契约（同设备输出）
    smoke_generator.write_matrix(data / "output" / "A_gm.bin", packed, "complex64")
    smoke_generator.write_matrix(data / "output" / "W_gm.bin", pivots, "int32")
    results = smoke_runner.compare_cli_case(
        "cgetrf", case, data, case["outputs"], suite
    )
    assert [item["passed"] for item in results] == [True, True], results
    assert [item["strategy"] for item in results] == ["lu_residual", "pivot"]
    # 全零设备输出：后向判据必须判败 LU，主元本身仍合法
    smoke_generator.write_matrix(
        data / "output" / "A_gm.bin", np.zeros_like(original), "complex64"
    )
    results = smoke_runner.compare_cli_case(
        "cgetrf", case, data, case["outputs"], suite
    )
    assert [item["passed"] for item in results] == [False, True], results


# cpotrf 冒烟判据已迁到声明式框架（tests/cpotrf/st/cases.json 的 accuracy：
# relative, rtol=1e-4, mismatch_rate=1e-4, diagonal_positive），存量脚本的回归防护
# 等价地跑在公共 compare 模块上——判据同源，不再经由已删除的 verify_result.py。
CPOTRF_ACCURACY = {
    "strategy": "relative",
    "rtol": 1e-4,
    "mismatch_rate": 1e-4,
    "diagonal_positive": True,
}


def cpotrf_verdict(upper, gm, std):
    """Run the declared cpotrf accuracy gate; returns ``(passed, detail)``."""
    return smoke_compare.relative_compare(
        np.asarray(gm, dtype=np.complex64),
        np.asarray(std, dtype=np.complex64),
        "upper" if upper else "lower",
        CPOTRF_ACCURACY["rtol"],
        CPOTRF_ACCURACY["mismatch_rate"],
        CPOTRF_ACCURACY["diagonal_positive"],
    )


@pytest.mark.parametrize("upper", (True, False))
@pytest.mark.parametrize("field", ("gm", "std"))
@pytest.mark.parametrize("bad", (float("nan"), float("inf")))
def test_cpotrf_nonfinite_output_or_reference_is_rejected(upper, field, bad):
    n = 4
    factor = np.triu(np.ones((n, n), dtype=np.complex64) * 3)
    gm = factor.copy()
    std = factor.copy()
    index = (0, 1) if upper else (1, 0)
    if field == "gm":
        gm[index] = bad
    else:
        std[index] = bad
    passed, detail = cpotrf_verdict(upper, gm, std)
    assert not passed, detail
    assert not detail["finite"], detail


@pytest.mark.parametrize("upper", (True, False))
@pytest.mark.parametrize("field", ("gm", "std"))
@pytest.mark.parametrize("bad", (float("nan"), float("inf")))
def test_cpotrf_nonfinite_unselected_triangle_is_ignored(upper, field, bad):
    n = 4
    gm = np.eye(n, dtype=np.complex64)
    std = gm.copy()
    index = (1, 0) if upper else (0, 1)
    if field == "gm":
        gm[index] = bad
    else:
        std[index] = bad
    assert cpotrf_verdict(upper, gm, std)[0]


@pytest.mark.parametrize("bad", (float("nan"), float("inf")))
def test_cpotrf_nonfinite_solution_is_not_diluted_by_mismatch_fraction(bad):
    n = 256
    factor = np.triu(np.ones((n, n), dtype=np.complex64) * 3)
    gm = factor.copy()
    gm[0, 1] = bad
    passed, detail = cpotrf_verdict(True, gm, factor)
    assert not passed, detail
    assert not detail["finite"], detail


def test_cpotrf_existing_finite_mismatch_fraction_is_preserved():
    n = 256
    factor = np.triu(np.ones((n, n), dtype=np.complex64) * 3)
    gm = factor.copy()
    gm[0, 1] += 1e-3
    passed, detail = cpotrf_verdict(True, gm, factor)
    assert passed, detail
    assert detail["mismatch_rate"] > 0, "single bad element must still be reported"


@pytest.mark.parametrize("upper", (True, False))
def test_cpotrf_negative_diagonal_is_not_a_tolerated_mismatch(upper):
    n = 160
    reference = np.eye(n, dtype=np.complex64)
    result = reference.copy()
    result[-1, -1] = -1
    passed, detail = cpotrf_verdict(upper, result, reference)
    assert not passed, detail
    assert not detail["diagonal_positive_real"], detail


@pytest.mark.parametrize("upper", (True, False))
def test_cpotrf_nonreal_diagonal_is_not_a_tolerated_mismatch(upper):
    n = 160
    reference = np.eye(n, dtype=np.complex64)
    result = reference.copy()
    result[-1, -1] += 5j
    passed, detail = cpotrf_verdict(upper, result, reference)
    assert not passed, detail
    assert not detail["diagonal_positive_real"], detail


def test_cpotrf_finite_match_passes():
    n = 4
    factor = np.triu(np.ones((n, n), dtype=np.complex64) * 3)
    assert cpotrf_verdict(True, factor, factor.copy())[0]


def test_cpotrf_finite_large_error_still_fails():
    n = 4
    factor = np.triu(np.ones((n, n), dtype=np.complex64) * 3)
    gm = factor.copy()
    gm[1, 2] += 1.0
    assert not cpotrf_verdict(True, gm, factor)[0]


@pytest.mark.parametrize("operator", ("sgetrs", "cgetrs"))
@pytest.mark.parametrize("file", ("X_gm.bin", "X_gm_trans1.bin"))
def test_getrs_rejects_partial_binary_elements(tmp_path, operator, file):
    """声明式比对必须拒绝截短/带脏字节的设备输出（#202/#598 口径不变）。"""
    data = tmp_path / "tests" / operator / "assets" / "data"
    (data / "output").mkdir(parents=True)
    (data / "golden").mkdir()
    suite, case = getrs_suite(operator)
    n = 2
    case = dict(case, n=n, nrhs=1)
    dtype = np.float32 if operator == "sgetrs" else np.complex64
    name = "X" if file == "X_gm.bin" else "X_trans1"
    operand = case["outputs"][name]
    reference = np.ones((n, 1), dtype=dtype)
    reference.tofile(data / "golden" / operand["golden"])
    np.ones((n, 1), dtype=dtype).tofile(data / "output" / file)
    (data / "output" / file).write_bytes(
        (data / "output" / file).read_bytes() + b"\x00"
    )
    with pytest.raises(ValueError, match="corrupted binary file"):
        compare_declared_case(operator, case, data, {name: operand}, suite)


def compare_declared_case(operator, case, data, outputs, suite):
    """Run the declared comparator on staged data without any device binary."""
    return smoke_runner.compare_cli_case(operator, case, data, outputs, suite)


@pytest.mark.parametrize("operator", ("sgetrs", "cgetrs"))
def test_getrs_trans_outputs_are_verified_per_case(tmp_path, operator):
    """每个声明的 trans 档输出都参与比对；缺失任一档判失败而非静默跳过。"""
    data = tmp_path / "tests" / operator / "assets" / "data"
    (data / "output").mkdir(parents=True)
    (data / "golden").mkdir()
    module = getrs_golden(operator)
    suite, case = getrs_suite(operator)
    case = dict(case, n=2, nrhs=1)
    dtype = np.float32 if operator == "sgetrs" else np.complex64
    real_only = operator == "sgetrs"
    expected = {
        0: np.array([[1.0], [2.0]], dtype=dtype),
        1: np.array([[2.0] if real_only else [2.0 + 0j], [1.0]], dtype=dtype),
        2: np.array([[1.0 + 1j], [2.0 - 1j]], dtype=np.complex64),
    }
    for trans, (name, operand) in zip(module["TRANS_LIST"], case["outputs"].items()):
        reference = expected[trans].astype(dtype)
        reference.tofile(data / "golden" / operand["golden"])
        reference.tofile(data / "output" / operand["file"])
        results = compare_declared_case(operator, case, data, {name: operand}, suite)
        assert len(results) == 1 and results[0]["passed"], results
        assert results[0]["strategy"] == "relative"
    # 全部档位齐备：一次 compare_cli_case 覆盖所有声明输出
    results = compare_declared_case(operator, case, data, case["outputs"], suite)
    assert all(item["passed"] for item in results)
    assert len(results) == len(module["TRANS_LIST"])
    # 删除 trans=1 档输出：声明式比对不再有"缺档跳过"，必须抛错
    (data / "output" / "X_gm_trans1.bin").unlink()
    with pytest.raises((ValueError, OSError)):
        compare_declared_case(operator, case, data, case["outputs"], suite)


@pytest.mark.parametrize("operator", ("sgetrs", "cgetrs"))
def test_getrs_wrong_trans_output_fails(tmp_path, operator):
    """trans=1 档输出错误必须判失败且失败可归因于该档（issue #637 口径）。"""
    data = tmp_path / "tests" / operator / "assets" / "data"
    (data / "output").mkdir(parents=True)
    (data / "golden").mkdir()
    module = getrs_golden(operator)
    suite, case = getrs_suite(operator)
    case = dict(case, n=2, nrhs=1)
    dtype = np.float32 if operator == "sgetrs" else np.complex64
    for trans, operand in zip(module["TRANS_LIST"], case["outputs"].values()):
        reference = np.full((2, 1), 2.0, dtype=dtype)
        reference.tofile(data / "golden" / operand["golden"])
        actual = reference.copy()
        if trans == 1:
            actual[0, 0] += 0.1
        actual.tofile(data / "output" / operand["file"])
    results = compare_declared_case(operator, case, data, case["outputs"], suite)
    assert [item["passed"] for item in results] == [
        trans != 1 for trans in module["TRANS_LIST"]
    ], results


def test_batched_missing_output_file_is_fatal(tmp_path):
    # 批量声明的 3-D 输出同样直接读失败（声明式 runner 记为用例失败而非跳过），
    # 截断与多写都按 ValueError 上报，避免整块缺失被占比掩盖。
    shape = (2, 4, 4)
    with pytest.raises((FileNotFoundError, ValueError)):
        smoke_compare.read_matrix(tmp_path / "Ainv_gm.bin", np.complex64, shape)
    written = tmp_path / "Ainv_gm.bin"
    np.ones(shape, dtype=np.complex64).tofile(written)
    written.write_bytes(written.read_bytes()[:-4])
    with pytest.raises(ValueError):
        smoke_compare.read_matrix(written, np.complex64, shape)


def test_cpotrf_missing_output_file_is_fatal(tmp_path):
    # 算子输出缺失时读取必须直接失败（声明式 runner 把它记为用例失败而非跳过）。
    n = 4
    shape = (n, n)
    with pytest.raises((FileNotFoundError, ValueError)):
        smoke_compare.read_matrix(tmp_path / "U_gm.bin", np.complex64, shape)
    truncated = tmp_path / "U_gm.bin"
    factor = np.triu(np.ones(shape, dtype=np.complex64) * 3)
    factor.tofile(truncated)
    truncated.write_bytes(truncated.read_bytes()[:-4])
    with pytest.raises(ValueError):
        smoke_compare.read_matrix(truncated, np.complex64, shape)


def test_cgeqrf_missing_output_file_is_fatal(tmp_path):
    # 声明式 runner 读缺失或截断的 QR 输出必须直接失败（记为用例失败而非跳过）。
    with pytest.raises((FileNotFoundError, ValueError)):
        smoke_compare.read_matrix(tmp_path / "R_gm.bin", np.complex64, (16, 16))
    written = tmp_path / "R_gm.bin"
    np.eye(16, dtype=np.complex64).tofile(written)
    written.write_bytes(written.read_bytes()[:-4])
    with pytest.raises(ValueError):
        smoke_compare.read_matrix(written, np.complex64, (16, 16))


def test_cgeqrf_upper_triangle_error_fails_dqrt01():
    # A=I、Q=I（tau=0）、R=I 且 R[0,1]=1e-4：|A-QR| 的最大偏差落在重构容差（2^-13）之内、
    # Q 精确正交，只剩 DQRT01（相对 LAPACK 参考的残差比约 105 > 10）判负。
    # 三判据合取里去掉 DQRT01 后，上三角出错的输出会被判通过。
    n = 16
    a = np.eye(n, dtype=np.complex64)
    factor = a.copy()
    factor[0, 1] = np.float32(1e-4)
    passed, detail = qr_verdict(a, factor, np.zeros(n, dtype=np.complex64))
    assert not passed, detail
    assert not detail["dqrt01_passed"], detail
    assert detail["reconstruction_passed"] and detail["orthogonality_passed"], detail


@pytest.mark.parametrize(("r_entry", "expected"), [(0.0, True), (1e-4, False)])
def test_cgeqrf_zero_input_requires_zero_residual(r_entry, expected):
    n = 16
    a = np.zeros((n, n), dtype=np.complex64)
    factor = a.copy()
    factor[0, 1] = r_entry
    passed, detail = qr_verdict(a, factor, np.zeros(n, dtype=np.complex64))
    assert passed is expected, detail


def test_cgeqrf_exact_lapack_factorization_passes():
    # 非对称随机矩阵 + LAPACK cgeqrf 的精确输出（紧凑形式 + tau）：行主序读回后语义
    # 矩阵不变，精确 QR 必须判过（legacy 用列主序文件表达同一契约）
    n = 8
    rng = np.random.default_rng(3)
    a = (rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))).astype(
        np.complex64
    )
    compact, tau, _work, info = scipy.linalg.lapack.cgeqrf(np.asfortranarray(a))
    assert info == 0
    passed, detail = qr_verdict(a, compact, tau)
    assert passed, detail


# ---------------------------------------------------------------------------
CPOTRF_MODERATE_ERROR = (
    5e-4  # TOLERANCE×因子最大模 3(3e-4) < 偏差 < 该阈值放宽 10 倍后的 3e-3
)
BATCHED_MODERATE_ERROR = 2e-2  # rtol + atol(1e-2) < 偏差 < 放宽 10 倍后的阈值
CPOTRF_TOLERATED_FRACTION = 1e-2  # ERROR_TOL 放宽 100 倍后的占比上限


def test_cpotrf_moderate_element_error_is_rejected():
    # 单个元素偏 5e-4：在 rtol = 1e-4 × 因子最大模 3 = 3e-4 下不合格，且 1/2080 的错配占比超过 mismatch_rate = 1e-4；
    # rtol 放宽 10 倍或 mismatch_rate 放宽 100 倍后都会判过
    n = 64
    factor = np.triu(np.ones((n, n), dtype=np.complex64) * 3)
    gm = factor.copy()
    gm[0, 0] += CPOTRF_MODERATE_ERROR
    passed, detail = cpotrf_verdict(True, gm, factor)
    assert not passed, detail
    assert detail["mismatch_rate"] > CPOTRF_ACCURACY["mismatch_rate"], detail
    # 夹具自身的两个边界：错配占比落在 (mismatch_rate, mismatch_rate × 100) 内，元素偏差落在两个阈值之间
    assert 1e-4 < 1 / (n * (n + 1) / 2) <= CPOTRF_TOLERATED_FRACTION
    assert 1e-4 * 3 < CPOTRF_MODERATE_ERROR < 1e-3


def test_cpotrf_small_factor_rejects_hundredfold_error():
    # 因子量级 1e-6 时 rtol×scale=1e-10；偏差 1e-4 是参考元素的 100 倍，
    # 固定 1e-4 的旧绝对阈值会判过，相对阈值必须判失败（#1149 第一类误判）。
    n = 64
    factor = np.triu(np.ones((n, n), dtype=np.complex64) * 1e-6)
    gm = factor.copy()
    gm[0, 1] = 1e-4
    assert not cpotrf_verdict(True, gm, factor)[0]


def test_cpotrf_large_factor_accepts_one_ulp_rounding():
    # 因子量级 1e4 时 rtol×scale=1.0；1 ULP≈9.77e-4 的舍入偏差应判过，
    # 固定 1e-4 的旧绝对阈值会把它误拒（#1149 第二类误判）。
    n = 64
    factor = np.triu(np.ones((n, n), dtype=np.complex64) * 1e4)
    gm = factor.copy()
    gm[1, 2] += np.spacing(np.float32(1e4))
    assert cpotrf_verdict(True, gm, factor)[0]


def test_cpotrf_zero_reference_factor_is_rejected():
    # 参考三角区全零时不能因为 0-0 差值为 0 就判过，须走显式早退并报告全零提示。
    n = 4
    zero = np.zeros((n, n), dtype=np.complex64)
    passed, detail = cpotrf_verdict(True, zero, zero)
    assert not passed, detail
    assert detail["reference_scale"] == 0.0, detail


def test_batched_moderate_error_beyond_mismatch_allowance_is_rejected():
    # 批内前 2 个矩阵的全部对角元各偏 2e-2（超出 rtol + atol = 1e-2）：旧整批平均口径
    # 占比 64/524288 ≈ 1.2e-4 仅略高于 mismatch_rate = 1e-4，大批次几乎把两个整块错
    # 误矩阵稀释成假通过（issue #1245）。预算按单个矩阵独立判定后，每阵占比 3.1e-2
    # 远超预算，判负并指出批次索引；mismatch_rate 放宽到 1e-2 也按矩阵计——整块错
    # 误矩阵（占比 1）不因批量大被稀释，单阵 10 个超差元素（9.8e-3）放行、11 个
    # （1.07e-2）判负，防漏检与防掩盖两端都成立。
    n, batch = 32, 512
    a = np.repeat(np.eye(n, dtype=np.complex64)[np.newaxis], batch, axis=0)
    output = a.copy()
    diagonal = np.arange(n)
    output[:2, diagonal, diagonal] += BATCHED_MODERATE_ERROR
    passed, detail = inverse_verdict(output, a)
    assert not passed, detail
    assert detail["mismatch_batch"] == 0
    assert detail["mismatched_elements"] == n
    assert detail["mismatch_rate"] == n / (n * n), detail
    assert inverse_verdict(output, a, rtol=5e-2, atol=5e-2)[0]
    sparse = a.copy()
    sparse[3, 0, :10] += BATCHED_MODERATE_ERROR
    assert inverse_verdict(sparse, a, mismatch_rate=1e-2)[0]
    sparse[3, 0, 10] += BATCHED_MODERATE_ERROR
    passed, detail = inverse_verdict(sparse, a, mismatch_rate=1e-2)
    assert not passed, detail
    assert detail["mismatch_batch"] == 3


# ---------------------------------------------------------------------------
# qr_residual 其余判定阈值的钉住（夹具自 legacy data/verify_result.py 的回归迁移而来）。
# 除 DQRT01（见上）之外的阈值都没有被现有用例触达：重构判据的混合容差（rtol / atol）、
# 逐元素通过率下限（mismatch_rate）、ULP 锚定硬限的下限（hard_limit_floor），以及 Q 的正交性
# 上限（ortho_tol）。下面每个夹具只让一条判据判负；阈值被放宽后同一份输出会判过。
# ---------------------------------------------------------------------------
CGEQRF_TINY_ERROR = 3e-4  # 混合容差(2 × 2^-13 ≈ 2.4e-4) < 偏差 < 容差放宽 8 倍后的阈值
CGEQRF_SPREAD_ERROR = 5e-3  # 硬限之下；错配占比介于 FAIL_RATIO 与其 50 倍之间
CGEQRF_LARGE_NORM = 1e4  # 让单个元素的中等偏差相对列范数很小，DQRT01 与通过率判据都放行
CGEQRF_STRAY_TAU = 2e-4  # 平凡反射器被写回的非零 tau：Q 首列模长变成 1 - 2e-4


def test_declared_qr_accuracy_matches_the_legacy_thresholds():
    """cases.DEFAULT_ACCURACY 的 qr_residual 缺省须等于 legacy verify 的常量表。"""
    assert CGEQRF_DEFAULTS == {
        "rtol": 2.0**-13,
        "atol": 2.0**-13,
        "mismatch_rate": 0.01,
        "dqrt01_factor": 10.0,
        "dqrt01_floor": 10.0,
        "dqrt01_cap": 30.0,
        "ulp_factor": 32.0,
        "hard_limit_floor": 1e-2,
        "ortho_tol": 1e-4,
        "eps": 2.0**-24,
    }


@pytest.mark.parametrize(
    ("error", "rows"), ((CGEQRF_TINY_ERROR, 16), (CGEQRF_SPREAD_ERROR, 9))
)
def test_cgeqrf_zero_matrix_with_nonzero_factor_is_rejected(error, rows):
    # A = 0 时 DQRT01 的分母为 0、直接返回比值 0（#854），Q = I 精确正交，5e-3 的偏差也在硬限之下：
    # 重构判据是唯一能拒掉"把零矩阵分解成非零 R"的判据。3e-4 铺满上三角、5e-3 铺满前 9 行的上三角，
    # 错配占比分别为 53% 与 42%：容差放宽 8 倍、通过率判据去掉或 mismatch_rate 放宽到 0.5 后都会判过
    n = 16
    zero = np.zeros((n, n), dtype=np.complex64)
    factor = np.triu(np.full((n, n), error, dtype=np.complex64))
    factor[rows:] = 0
    passed, detail = qr_verdict(zero, factor, np.zeros(n, dtype=np.complex64))
    assert not passed, detail
    assert not detail["reconstruction_passed"], detail
    assert (
        CGEQRF_DEFAULTS["mismatch_rate"]
        < detail["mismatch_rate"]
        <= CGEQRF_DEFAULTS["mismatch_rate"] * 100
    ), detail


@pytest.mark.parametrize(("outlier", "expected"), ((5e-3, True), (5e-2, False)))
def test_cgeqrf_single_outlier_on_large_norm_matrix(outlier, expected):
    # A = 1e4·I、Q = I、R[0,1] 偏离 outlier：偏差相对列范数只有 1e-7 量级，DQRT01 放行；错配只占 1/256，
    # 通过率与范数判据也放行——单个元素的绝对误差只由硬限下限（1e-2）把守。hard_limit_floor 放宽到 1.0 后
    # 5e-2 判过，收紧到 1e-3 后 5e-3 被误拒
    n = 16
    a = np.eye(n, dtype=np.complex64) * CGEQRF_LARGE_NORM
    factor = a.copy()
    factor[0, 1] = outlier
    passed, detail = qr_verdict(a, factor, np.zeros(n, dtype=np.complex64))
    assert passed is expected, detail
    assert detail["reconstruction_hard_limit"] == CGEQRF_DEFAULTS["hard_limit_floor"]


def test_cgeqrf_moderate_residual_ratio_exceeds_dqrt01_floor():
    # A = I、Q = I、R[0,1] = 2e-5：残差比值 e / (m·‖A‖₁·eps32) ≈ 21，高于 DQRT01 的阈值下限 10、低于上限 30；
    # 偏差在混合容差以内、Q 精确正交，只有 DQRT01 判负。既有用例只证明了比值 105 被拒（阈值 ≤ 105）
    n = 16
    a = np.eye(n, dtype=np.complex64)
    factor = a.copy()
    factor[0, 1] = 2e-5
    passed, detail = qr_verdict(a, factor, np.zeros(n, dtype=np.complex64))
    assert not passed, detail
    assert not detail["dqrt01_passed"], detail
    assert detail["reconstruction_passed"] and detail["orthogonality_passed"], detail
    assert (
        CGEQRF_DEFAULTS["dqrt01_floor"]
        < detail["dqrt01_ratio"]
        <= CGEQRF_DEFAULTS["dqrt01_cap"]
    ), detail


def test_cgeqrf_non_unitary_q_from_stray_tau_is_rejected():
    # A = blockdiag(0, 随机块)：首列为零，LAPACK 的精确 QR 给出 tau[0] = 0、R 的首行为零。kernel 若给这个
    # 平凡反射器写回非零的 tau[0]，用 cungqr 重建的 Q 首列模长变成 1 - 2e-4（max|Q^H Q - I| ≈ 4e-4），
    # 而 A = QR 仍然精确成立：只有正交性判据判负，ortho_tol 放宽 10 倍后判过
    n = 16
    rng = np.random.default_rng(11)
    noise = rng.standard_normal
    a = np.zeros((n, n), dtype=np.complex64)
    a[1:, 1:] = (noise((n - 1, n - 1)) + 1j * noise((n - 1, n - 1))).astype(
        np.complex64
    )
    compact, tau, _work, info = scipy.linalg.lapack.cgeqrf(np.asfortranarray(a))
    assert info == 0 and tau[0] == 0
    assert qr_verdict(a, compact, tau)[0]
    stray = np.array(tau, dtype=np.complex64, copy=True)
    stray[0] = CGEQRF_STRAY_TAU
    passed, detail = qr_verdict(a, compact, stray)
    assert not passed, detail
    # 夹具只让正交性判负：DQRT01 与重构判据都通过
    assert not detail["orthogonality_passed"], detail
    assert detail["dqrt01_passed"] and detail["reconstruction_passed"], detail
    assert qr_verdict(a, compact, stray, ortho_tol=1e-3)[0]


def test_qr_tau_size_mismatch_and_nonfinite_are_hard_failures():
    """tau 长度不等于 min(m, n)（#464）与非有限因子都必须直接判负，不进占比预算。"""
    identity = np.eye(8, dtype=np.complex64)
    passed, detail = qr_verdict(identity, identity, np.zeros(7, dtype=np.complex64))
    assert not passed and "tau size mismatch" in detail["reason"], detail
    nan_factor = np.array(identity, dtype=np.complex64)
    nan_factor[0, 0] = complex(np.nan, 0.0)
    passed, detail = qr_verdict(identity, nan_factor, np.zeros(8, dtype=np.complex64))
    assert not passed and not detail["finite"], detail
