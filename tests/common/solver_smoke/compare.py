# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Common comparison strategies for declared smoke suites.

判据与存量脚本同源，迁移不改变严格度。用例必须显式声明精度策略（见 cases.py 的
``accuracy``），阈值缺省按 dtype 默认表取值：

- ``relative``：逐元素 ``|actual - golden| <= rtol * max|golden|``（阈值跟随参考
  量级，对应 cpotrf 存量 ``verify_result.py`` 口径），按 ``mismatch_rate`` 判定。
- ``absolute``：逐元素 ``|actual - golden| <= atol`` 的固定阈值比对。
- ``residual``：后向残差判据——用设备因子在声明三角上重建 ``L@L.H`` 并与原矩阵
  比较，残差按 ``n·‖A‖₁·eps`` 归一化（对应 spotrf 存量口径）。

``diagonal_positive``（relative/residual 默认开启）要求 Cholesky 因子对角元为正
实数。逐元素 MERE/MARE 始终作为诊断输出；声明 ``max_mere`` / ``max_mare`` 时参与
判定。二进制读取统一走 ``tests/utils/verify_utils.read_binary_strict``（截断或脏
字节直接失败，见 issue #202/#598），杜绝静默丢元素。
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "utils"))
from verify_utils import read_binary_strict  # noqa: E402

# 测试二进制按 ``<stem>_gm.bin`` 约定读写矩阵，声明缺省沿用该后缀。
OUTPUT_SUFFIX = "_gm"
TRIANGLES = {"lower": np.tril, "upper": np.triu}
_EPSILON = {
    "float32": 2.0**-23,
    "float64": 2.0**-52,
    "complex64": 2.0**-23,
    "complex128": 2.0**-52,
}


def read_matrix(path, dtype, shape):
    """Read a raw row-major matrix file with strict size validation."""
    rows, columns = shape
    if rows < 1 or columns < 1:
        raise ValueError(f"invalid matrix shape {shape} for {path}")
    return read_binary_strict(path, np.dtype(dtype), rows * columns).reshape(
        rows, columns
    )


def triangle_mask(kind, shape):
    """Boolean mask of the triangle the operator actually writes."""
    if kind not in TRIANGLES:
        raise ValueError(f"triangle must be one of {sorted(TRIANGLES)}, got {kind!r}")
    return TRIANGLES[kind](np.ones(shape, dtype=bool))


def region_mask(triangle, shape):
    """Triangle mask when declared, full-matrix mask otherwise."""
    if triangle in TRIANGLES:
        return triangle_mask(triangle, shape)
    return np.ones(shape, dtype=bool)


def _adjoint(matrix):
    return matrix.conj().T if np.iscomplexobj(matrix) else matrix.T


def _comparison_array(values):
    """Widen int32 before subtraction and abs, including abs(INT32_MIN)."""
    array = np.asarray(values)
    return array.astype(np.int64) if array.dtype == np.int32 else array


def elementwise_errors(actual, reference, mask):
    """MERE / MARE over the compared triangle (diagnostics by default)."""
    actual = _comparison_array(actual)
    reference = _comparison_array(reference)
    delta = np.abs(actual[mask] - reference[mask])
    if delta.size == 0:
        return 0.0, 0.0
    scale = np.abs(reference[mask])
    floor = np.finfo(np.float32).tiny
    mere = float(np.max(delta / np.maximum(scale, floor)))
    mare = float(np.max(delta)) / max(float(np.max(scale)), floor)
    return mere, mare


def cholesky_residual(original, factor, triangle, limit=16.0):
    """Backward-stable Cholesky gate restricted to the selected triangle."""
    epsilon = _EPSILON.get(np.asarray(factor).dtype.name)
    if epsilon is None:
        raise ValueError(f"unsupported comparison dtype {np.asarray(factor).dtype}")
    work = np.complex128 if np.iscomplexobj(factor) else np.float64
    mask = triangle_mask(triangle, factor.shape)
    selected = np.asarray(original, dtype=work) * mask
    selected = selected + (_adjoint(selected) - np.diag(np.diagonal(selected)))
    kept = np.asarray(factor, dtype=work) * mask
    reconstructed = (
        _adjoint(kept) @ kept if triangle == "upper" else kept @ _adjoint(kept)
    )
    residual = reconstructed - selected
    diagonal_ok, _scale = _diagonal_positive(kept, mask)
    finite_ok = bool(np.isfinite(residual).all()) and bool(np.isfinite(kept).all())
    divisor = factor.shape[0] * float(np.linalg.norm(selected, 1)) * epsilon
    normalized = (
        float(np.linalg.norm(residual, 1)) / divisor if divisor > 0 else float("inf")
    )
    passed = bool(finite_ok and diagonal_ok and normalized <= limit)
    return passed, {
        "normalized_residual": normalized,
        "residual_limit": float(limit),
        "max_abs_residual": float(np.max(np.abs(residual))) if residual.size else 0.0,
        "diagonal_positive_real": diagonal_ok,
        "finite": finite_ok,
    }


def _diagonal_positive(kept, mask):
    """Cholesky factors need a strictly positive real diagonal on the kept triangle."""
    diagonal = np.diagonal(kept)
    if diagonal.size == 0:
        return False, 0.0
    scale = float(np.max(np.abs(kept[mask]))) if np.any(mask) else 0.0
    ok = bool(np.all(np.real(diagonal) > 0)) and bool(
        np.all(np.abs(np.imag(diagonal)) <= scale * 1e-4)
    )
    return ok, scale


def _threshold_compare(actual, reference, mask, threshold, mismatch_rate):
    """Count triangle elements beyond a fixed threshold; ratio form is the gate."""
    diff = np.zeros_like(np.asarray(actual))
    np.subtract(actual, reference, out=diff, where=mask)
    mismatched = np.abs(diff)[mask] > threshold
    count = int(np.count_nonzero(mask))
    rate = float(np.count_nonzero(mismatched)) / count if count else 1.0
    return rate <= float(mismatch_rate), rate


def relative_compare(
    actual, reference, triangle, rtol, mismatch_rate=0.0, diagonal_positive=None
):
    """Scale-relative element gate: |diff| <= rtol * max|reference| on the region.

    阈值缩放必须来自 CPU 参考因子：否则整体量级错误的设备因子会同时抬高 scale 与
    threshold，形成假通过（与存量 verify_result.py 对齐）。
    """
    if diagonal_positive is None:
        diagonal_positive = triangle in TRIANGLES
    mask = region_mask(triangle, np.shape(actual))
    reference_view = _comparison_array(reference)
    actual_view = _comparison_array(actual)
    diagonal_ok, _actual_scale = _diagonal_positive(actual_view, mask)
    finite_ok = bool(np.isfinite(reference_view[mask]).all()) and bool(
        np.isfinite(actual_view[mask]).all()
    )
    scale = float(np.max(np.abs(reference_view[mask]))) if np.any(mask) else 0.0
    detail = {
        "reference_scale": scale,
        "element_threshold": float(rtol) * scale,
        "diagonal_positive_real": diagonal_ok,
        "finite": finite_ok,
    }
    if scale == 0:
        detail.update({"reason": "reference is all zero", "mismatch_rate": 1.0})
        return False, detail
    rate, ratio = _threshold_compare(
        actual_view, reference_view, mask, float(rtol) * scale, mismatch_rate
    )
    detail.update({"mismatch_rate": ratio, "mismatch_limit": float(mismatch_rate)})
    gates = [finite_ok, rate]
    if diagonal_positive:
        gates.append(diagonal_ok)
    return bool(all(gates)), detail


def absolute_compare(
    actual, reference, triangle, atol, mismatch_rate=0.0, diagonal_positive=None
):
    """Fixed-absolute element gate: |diff| <= atol on the compared region."""
    if diagonal_positive is None:
        diagonal_positive = triangle in TRIANGLES
    mask = region_mask(triangle, np.shape(actual))
    reference_view = _comparison_array(reference)
    actual_view = _comparison_array(actual)
    finite_ok = bool(np.isfinite(reference_view).all()) and bool(
        np.isfinite(actual_view).all()
    )
    diagonal_ok, _scale = _diagonal_positive(actual_view, mask)
    rate, ratio = _threshold_compare(
        actual_view, reference_view, mask, float(atol), mismatch_rate
    )
    detail = {
        "absolute_threshold": float(atol),
        "mismatch_rate": ratio,
        "mismatch_limit": float(mismatch_rate),
        "diagonal_positive_real": diagonal_ok,
        "finite": finite_ok,
    }
    gates = [finite_ok, rate]
    if diagonal_positive:
        gates.append(diagonal_ok)
    return bool(all(gates)), detail


def _compare_by_strategy(
    strategy, name, triangle, original, actual, reference, accuracy
):
    """Run one declared accuracy strategy and return ``(passed, detail)``."""
    if strategy == "residual":
        if original is None:
            raise ValueError(
                f"output {name!r}: residual accuracy needs the declared input matrix"
            )
        return cholesky_residual(
            original,
            actual,
            triangle,
            accuracy.get("residual_limit", 16.0),
        )
    if reference is None:
        raise ValueError(
            f"output {name!r}: {strategy} accuracy needs a golden reference"
        )
    # resolve_accuracy guarantees rtol/atol for the reference-based strategies.
    if strategy == "relative":
        return relative_compare(
            actual,
            reference,
            triangle,
            accuracy.get("rtol"),
            accuracy.get("mismatch_rate", 0.0),
            accuracy.get("diagonal_positive"),
        )
    return absolute_compare(
        actual,
        reference,
        triangle,
        accuracy.get("atol"),
        accuracy.get("mismatch_rate", 0.0),
        accuracy.get("diagonal_positive"),
    )


def compare_operand(operand, actual, reference, original=None, accuracy=None):
    """Compare one declared output operand; returns ``(passed, detail)``.

    ``accuracy`` 为 ``cases.resolve_accuracy`` 的解析结果（策略 + 阈值 + dtype
    默认值合并）；缺失即报错——精度标准必须在 cases.json 中声明。
    """
    name = operand.get("name", "operand")
    accuracy = dict(accuracy or {})
    strategy = accuracy.get("strategy")
    if strategy not in ("relative", "absolute", "residual"):
        raise ValueError(
            f"output {name!r}: declared accuracy strategy is missing or invalid: {strategy!r}"
        )
    triangle = operand.get("triangle")
    mask = region_mask(triangle, np.shape(actual))
    mere, mare = (
        elementwise_errors(actual, reference, mask)
        if reference is not None
        else (None, None)
    )
    passed, detail = _compare_by_strategy(
        strategy, name, triangle, original, actual, reference, accuracy
    )
    for bound_key, value in (("max_mere", mere), ("max_mare", mare)):
        if bound_key in operand:
            if value is None:
                raise ValueError(
                    f"output {name!r}: {bound_key} needs a golden reference"
                )
            passed = passed and bool(value <= float(operand.get(bound_key)))
    detail.update(
        {
            "strategy": strategy,
            "operand": name,
            "triangle": triangle,
            "mere": mere,
            "mare": mare,
        }
    )
    return passed, detail


def summary_record(op, results):
    """One JSON-able summary row for the operator run."""
    passed = sum(1 for record in results if record["passed"])
    return {
        "op": op,
        "summary": True,
        "cases": len(results),
        "passed": passed,
        "failed": len(results) - passed,
    }


def as_json(record):
    return json.dumps(record, default=str)
