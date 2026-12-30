# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""cholesky fixtures 防回归（issue #744）：README 用例计数与 case_specs 同步、zip 配对长度一致。"""

import ast
import re
import runpy
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

FIXTURES_DIR = Path(__file__).resolve().parent
README = FIXTURES_DIR / "README.md"
# en 镜像携带同一计数句：只核 zh 侧会放走 en 侧的数字漂移
README_EN = FIXTURES_DIR / "README_en.md"
sys.path.insert(0, str(FIXTURES_DIR))
import fixtures  # noqa: E402

FIVE_INTERFACES = ("cpotrf", "cpotrs", "cpotri", "cpotrfBatched", "cpotrsBatched")


def test_readme_case_count_matches_case_specs():
    """README「五个接口共 N 条」必须等于 case_specs 实际总数（#651 事故）。"""
    match = re.search(r"五个接口共 (\d+) 条测试", README.read_text(encoding="utf-8"))
    assert match, "README 缺少「五个接口共 N 条测试」计数句"
    actual = {op: len(list(fixtures.case_specs(op))) for op in FIVE_INTERFACES}
    assert int(match.group(1)) == sum(actual.values()), (
        f"README 声称 {match.group(1)} 条，实际 {sum(actual.values())} 条：{actual}"
    )
    match_en = re.search(
        r"[Ff]ive APIs total (\d+) tests", README_EN.read_text(encoding="utf-8")
    )
    assert match_en, "README_en.md 缺少「The five APIs total N tests」计数句"
    assert int(match_en.group(1)) == sum(actual.values()), (
        f"README_en.md 声称 {match_en.group(1)} 条，实际 {sum(actual.values())} 条"
    )


def _length(node, module):
    if isinstance(node, ast.Name):
        value = getattr(module, node.id)
    elif isinstance(node, ast.Tuple):
        value = node.elts
    else:
        return None
    return len(value)


def _zip_calls():
    """fixtures.py 中全部 zip(...) 调用的 (行号, 节点) 列表。"""
    tree = ast.parse((FIXTURES_DIR / "fixtures.py").read_text(encoding="utf-8"))
    calls = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id == "zip":
                calls.append((node.lineno, node))
    return calls


@pytest.mark.parametrize("pair", _zip_calls(), ids=lambda pair: f"line{pair[0]}")
def test_zip_pairing_lengths_match(pair):
    """zip(X, Y) 配对迭代两侧长度必须相等，否则 zip 会静默丢弃用例。"""
    line, call = pair
    # 用 ast 枚举 fixtures.py 的全部 zip 调用（当前仅 BATCH_BOUNDARY_ORDERS 与
    # (True, False) 一处），任一侧长度被改即红；不依赖 Python 3.10 的
    # zip(strict=)，仓内声明支持 3.7。
    lengths = [_length(arg, fixtures) for arg in call.args]
    assert all(length is not None for length in lengths), (
        f"line {line}: zip 参数需为模块常量名或字面元组"
    )
    assert len(set(lengths)) == 1, (
        f"line {line}: zip 配对长度不一致 {lengths}，会静默丢弃用例"
    )


# fixtures.py 校验器的判定（read_case / verify_invalid_case / verify_residuals / lapack_ratio）：cpotrf_950 族
# 五个接口的 CTest 都以它判 PASS，此前 Host 回归 只守护用例计数与 zip 配对长度。


def _write_case(root, invalid, damage=None):
    """写一条 n=4、lda=ldb=6 的用例并返回其描述；damage 指定要改坏的输出。"""
    for name in ("input", "output"):
        (root / name).mkdir(parents=True, exist_ok=True)
    status = fixtures.STATUS_INVALID_VALUE if invalid else fixtures.STATUS_SUCCESS
    spec = fixtures.CaseSpec(
        index=0, n=4, nrhs=1, batch=1, upper=False, lda=6, ldb=6, expected_status=status
    )
    a = np.full((1, spec.n, spec.lda), fixtures.PADDING_SENTINEL, dtype=np.complex64)
    a[0, :, : spec.n] = np.arange(1, spec.n**2 + 1).reshape(spec.n, spec.n) * (1 + 2j)
    b = np.full((1, 1, spec.ldb), fixtures.PADDING_SENTINEL, dtype=np.complex64)
    b[0, 0, : spec.n] = 1 + np.arange(spec.n) * (2 + 1j)
    for operand, original in (("A", a), ("B", b)):
        output = original.copy()
        if damage == operand + " padding":
            output[0, 0, spec.n] = 0
        elif damage == operand + " value":
            output[0, 0, 0] = 99
        original.tofile(root / "input" / f"{spec.index}-{operand}.bin")
        output.tofile(root / "output" / f"{spec.index}-{operand}.bin")
    for folder, value in (("input", status), ("output", status + (damage == "info"))):
        np.array([value], np.int32).tofile(root / folder / f"{spec.index}-info.bin")
    return spec


@pytest.mark.parametrize(
    "invalid,damage,message",
    (
        (False, "A padding", "A padding: 0"),
        (False, "B padding", "B padding: 0"),
        (False, "info", "info: 0"),
        (True, "A value", "invalid-argument operand changed: 0/A"),
        (True, "B value", "invalid-argument operand changed: 0/B"),
        (True, "info", "invalid-argument info: 0"),
    ),
)
def test_verifier_rejects_damaged_outputs(tmp_path, invalid, damage, message):
    # 守护：成功用例的 A / B 行间隙 padding 须逐位不变、info 须等于预置值；非法参数用例的 A / B 须逐字节
    # 不变、info 须等于预置的负值。回退任一比对后，越界写坏行间隙、改写只读操作数或写错 info 的输出仍判 PASS
    spec = _write_case(tmp_path, invalid, damage)
    with pytest.raises(RuntimeError, match=message):
        if invalid:
            fixtures.verify_invalid_case(tmp_path, spec)
        else:
            fixtures.read_case(tmp_path, "cpotrf", spec)


@pytest.mark.parametrize("op,rejected", (("cpotrf", False), ("cpotrs", True)))
def test_solve_input_must_stay_read_only(tmp_path, op, rejected):
    # 守护：cpotrs 不得改写只读的 A。回退（去掉 read-only A 比对）后，把 A 整体覆盖掉的求解结果仍判 PASS；
    # cpotrf 原地写回因子，同一处改写必须放行
    spec = _write_case(tmp_path, False, "A value")
    if rejected:
        with pytest.raises(RuntimeError, match="read-only A: 0"):
            fixtures.read_case(tmp_path, op, spec)
    else:
        fixtures.read_case(tmp_path, op, spec)


@pytest.mark.parametrize("upper", (False, True))
def test_cpotri_verifier_checks_unselected_triangle(tmp_path, upper):
    for directory in ("input", "output", "golden"):
        (tmp_path / directory).mkdir()
    matrix = np.eye(2, dtype=np.complex64)[None]
    coordinates = (1, 0) if upper else (0, 1)
    row, column = coordinates
    operand = matrix.copy()
    operand[0, row, column] = -17 + 3j
    for name in ("input", "output"):
        folder = tmp_path / name
        fixtures.pack(operand, 3).tofile(folder / "0-A.bin")
        (folder / "0-B.bin").write_bytes(b"")
        np.zeros(1, np.int32).tofile(folder / "0-info.bin")
    (tmp_path / "input/manifest.tsv").write_text(f"0\t2\t0\t1\t{int(upper)}\t3\t3\t0\n")
    np.savez(
        tmp_path / "golden/0.npz", golden=matrix, original_a=operand, cpu_fp32=matrix
    )
    fixtures.verify(tmp_path, "cpotri")

    operand[0, row, column] = 34 - 7j
    fixtures.pack(operand, 3).tofile(tmp_path / "output/0-A.bin")
    with pytest.raises(RuntimeError, match="unselected A triangle: 0"):
        fixtures.verify(tmp_path, "cpotri")


def _record(case, cpu, ratio):
    """返回一条 verify_residuals 的记录（单个矩阵）。"""
    return {"case": case, "cpu_ratio": np.array([cpu]), "ratio": np.array([ratio])}


@pytest.mark.parametrize("op", FIVE_INTERFACES)
def test_verify_residuals_rejects_ratio_above_cpu_reference(op):
    # 守护：设备输出的 LAPACK 残差比超过 5 倍 CPU 参考残差比（且不低于均值下限）即判负；回退（判过恒真、
    # 系数或均值下限系数放宽到 1000）后，残差比 CPU 参考差 50 倍的输出仍判 PASS
    with pytest.raises(RuntimeError, match="LAPACK residual: 0"):
        fixtures.verify_residuals(op, [_record(0, 1.0, 50.0)])


def test_inverse_residual_floor_keeps_threshold_when_reference_is_exact():
    # 守护：cpotri 的阈值下限 0.1，CPU 参考残差比接近 0 时阈值不能跟着退化为 0；回退（去掉下限）后，
    # 数值上正确的逆矩阵因阈值退化为 0 被误拒，而高于下限的残差仍须判负
    fixtures.verify_residuals("cpotri", [_record(0, 0.0, 0.09)])
    with pytest.raises(RuntimeError, match="LAPACK residual: 0"):
        fixtures.verify_residuals("cpotri", [_record(0, 0.0, 0.5)])


def test_cpotrf_residual_rejects_nonpositive_diagonal():
    # 守护：cpotrf 因子的对角线须有限、实部为正、虚部为 0——L·Lᴴ 的重构残差对整行 / 整列变号不敏感，只能靠
    # 显式检查拒绝；回退（去掉 np.where(invalid_diagonal, inf, ratio)）后，对角线为负的因子仍得到有限残差比并判 PASS
    factor = 2 * np.eye(4, dtype=np.complex64)
    original = factor @ factor.conj().T
    assert fixtures.lapack_ratio("cpotrf", original, factor, None, False) < 1
    factor[1, 1] = -2
    assert np.isinf(fixtures.lapack_ratio("cpotrf", original, factor, None, False))


@pytest.mark.parametrize("duplicate", (False, True))
def test_verify_rejects_incomplete_manifest(tmp_path, monkeypatch, duplicate):
    # cpotrf_950 迁入声明式框架后 data/ 薄封装已删除；本用例守护 fixtures.verify 的
    # require_complete 判定（完整 manifest 通过、残缺/重复 manifest 抛错），入口改为
    # 就地重建等价薄封装——显式 "cpotrf" 算子名口径不变（现由 st/golden.py 的 OP 声明，
    # 由 test_host_verify_rejects_zero_output.py 守护）。
    entry = tmp_path / "verify_result.py"
    entry.write_text(
        "import sys\n"
        "from pathlib import Path\n"
        f"sys.path.insert(0, {str(FIXTURES_DIR)!r})\n"
        "from fixtures import verify\n"
        "\n"
        'if __name__ == "__main__":\n'
        '    verify(Path(__file__).resolve().parent, "cpotrf", require_complete=True)\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(sys, "path", sys.path.copy())
    specs = [fixtures.CaseSpec(i, 0, 0, 1, False, 0, 0) for i in range(2)]
    monkeypatch.setattr(fixtures, "case_specs", lambda op: specs)
    fixtures.generate(tmp_path, "cpotrf")
    for source in (tmp_path / "input").glob("*.bin"):
        shutil.copyfile(source, tmp_path / "output" / source.name)
    runpy.run_path(str(entry), run_name="__main__")

    manifest = tmp_path / "input" / "manifest.tsv"
    first_row = manifest.read_text().splitlines(keepends=True)[0]
    manifest.write_text(first_row * (2 if duplicate else 1))
    with pytest.raises(RuntimeError, match="incomplete or duplicate cases"):
        runpy.run_path(str(entry), run_name="__main__")


# invalid_diagonal_factor 的阶数契约（issue #1724）：n < 1 显式拒绝、n == 1 的唯一对角位
# 直接取非法值、n > 1 的轮转主元公式保持不变。


@pytest.mark.parametrize("kind", fixtures.INVALID_FACTOR_KINDS)
def test_invalid_diagonal_factor_single_order_pins_pivot_zero(kind):
    """n=1 时唯一对角位置取非法值，不再对 n - 1 取模触发 ZeroDivisionError（#1724）。"""
    a, pivot = fixtures.invalid_diagonal_factor(kind, 1, 0, 1)
    assert pivot == 0
    expected = fixtures.INVALID_DIAGONAL_VALUES[kind]
    assert np.isnan(a[0, 0]) if np.isnan(expected) else a[0, 0] == expected


@pytest.mark.parametrize("n", (0, -2))
def test_invalid_diagonal_factor_rejects_nonpositive_order(n):
    """n < 1 显式抛 ValueError（#1724），非法阶数不得流到取模或 np.eye。"""
    with pytest.raises(ValueError, match="matrix order must be positive"):
        fixtures.invalid_diagonal_factor(fixtures.INVALID_FACTOR_KINDS[0], n, 0, 1)


def test_invalid_diagonal_factor_rotation_contract_unchanged():
    """n > 1 的轮转主元契约保持不变：invalid_pivot = 1 + matrix % (n - 1)（#1724）。"""
    for matrix, expected_pivot in ((0, 1), (2, 3), (3, 1)):
        _, pivot = fixtures.invalid_diagonal_factor(
            fixtures.INVALID_FACTOR_KINDS[0], 4, matrix, 1
        )
        assert pivot == expected_pivot


# fixture_runner.cpp（cpotrf_950 族设备二进制的 C++ fixture runner）的 info 槽位契约：
# RunCase 路径的零批量槽位由 1ada237 按 #1342 收进 InfoSlots，RunPerfCase 路径的手写
# 尺寸直到 !1544 才补齐；此前 Host 回归只守护 fixtures.py 侧，C++ 侧契约无人钉住。

FIXTURE_RUNNER = FIXTURES_DIR / "fixture_runner.cpp"


def _info_sizing_args(text):
    """返回 fixture_runner.cpp 中每处 "std::vector<int> info(" 的实参文本（括号配对）。"""
    marker = "std::vector<int> info("
    collected = []
    pos = text.find(marker)
    while pos >= 0:
        start = pos + len(marker)
        depth = 1
        idx = start
        while idx < len(text) and depth:
            depth += (text[idx] == "(") - (text[idx] == ")")
            idx += 1
        stop = idx - 1
        collected.append(text[start:stop])
        pos = text.find(marker, idx)
    return collected


def test_fixture_runner_info_sizing_goes_through_infoslots():
    """fixture_runner.cpp 的 info 槽位分配必须全部经 InfoSlots（#1342 槽位契约）。

    手写 batch?batch:1 尺寸会让零批量 PotrsBatched 用例分配空 info 向量，并在设备
    缓冲与落盘路径越界（RunCase 与 RunPerfCase 两处同根因，!1544 补齐第二处）；
    InfoSlots 按写入语义区分逐槽/首槽/零批量保留 1 槽。本守卫把契约钉在源码现实
    上：新增或回退任何手动尺寸分配点即时变红。
    """
    text = FIXTURE_RUNNER.read_text(encoding="utf-8")
    assert "size_t InfoSlots(Operation operation, int storageBatch)" in text, (
        "fixture_runner.cpp 缺少 InfoSlots 定义"
    )
    sites = _info_sizing_args(text)
    assert len(sites) >= 2, f"info 分配点数量异常：{sites}"
    for args in sites:
        assert "InfoSlots(" in args, f"info 分配未走 InfoSlots 槽位契约：{args.strip()}"
