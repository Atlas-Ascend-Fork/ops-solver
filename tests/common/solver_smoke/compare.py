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
- ``lu_residual``：LU 后向判据——用**设备自己返回的主元**（``pivots``）重排输入
  得 ``P·A``，用打包因子重建 ``L@U``，逐元素 ``|P·A − L@U| <= rtol * |P·A|``（参考
  为 0 处退化为绝对误差），超阈值占比须 ``<= mismatch_rate``（对应 getrf 族存量
  ``verify_result.py`` 口径）。LU 主元由实现决定、无法与 CPU 逐元素对齐，故只能后向判定。
- ``pivot``：主元合法性——一维 one-based 主元数组每项须落在 ``[i+1, rows]``
  （rows 取自声明的 ``input`` 操作数行数），越界直接判失败（对应 getrf 主元范围校验）。
- ``qr_residual``：QR 后向判据（对应 cgeqrf 存量 ``data/verify_result.py`` 的官方
  现行口径）——设备紧凑因子与 ``aux`` 声明的 tau 经 LAPACK cungqr 构造 Q，同时
  要求 DQRT01 残差 ``||R - Q^H A||_1 / (m·‖A‖₁·eps) <= min(cap, max(factor·ratio_cpu,
  floor))``、重构 ``Q·R ≈ A``（混合容差通过率 + ULP 锚定硬限，范数判据兜底）与正交性
  ``max|Q^H Q - I| <= ortho_tol``。复数 Householder 相位不唯一，不做逐元素比对。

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
from verify_utils import inverse_product, read_binary_strict  # noqa: E402

# 测试二进制按 ``<stem>_gm.bin`` 约定读写矩阵，声明缺省沿用该后缀。
OUTPUT_SUFFIX = "_gm"
# 与 cases.STRATEGIES 一致；此处独立列出避免 compare ← cases 的循环导入。
STRATEGY_NAMES = (
    "relative",
    "absolute",
    "residual",
    "lu_residual",
    "pivot",
    "inverse_residual",
    "qr_residual",
    "eigen_residual",
)
TRIANGLES = {"lower": np.tril, "upper": np.triu}
_EPSILON = {
    "float32": 2.0**-23,
    "float64": 2.0**-52,
    "complex64": 2.0**-23,
    "complex128": 2.0**-52,
}
# QR 判据的 ULP 锚定按存储元素的**实数轴**间距（复数存两个实部）：complex64 用
# float32 grid、complex128/float64 用 float64 grid，与存量 cgeqrf verify 的 ulp_f32 一致。
_ULP_REAL = {
    "float32": np.float32,
    "complex64": np.float32,
    "float64": np.float64,
    "complex128": np.float64,
}


def read_matrix(path, dtype, shape):
    """Read a raw row-major matrix (or vector) file with strict size validation.

    ``shape`` 为 1 元组（向量，如 cheevj 的特征值 W）、2 元组（单矩阵）或 3 元组
    （批量：batch、rows、columns）——求逆族的批量算子按 (batch, n, n) 连续存储，
    判据需要一个 batch 轴才能逐块校验。
    """
    if len(shape) not in (1, 2, 3) or any(int(dimension) < 1 for dimension in shape):
        raise ValueError(f"invalid matrix shape {shape} for {path}")
    count = int(np.prod(shape))
    return read_binary_strict(path, np.dtype(dtype), count).reshape(tuple(shape))


def triangle_mask(kind, shape):
    """Boolean mask of the triangle the operator actually writes."""
    if kind not in TRIANGLES:
        raise ValueError(f"triangle must be one of {sorted(TRIANGLES)}, got {kind!r}")
    return TRIANGLES[kind](np.ones(shape, dtype=bool))


def region_mask(triangle, shape):
    """Triangle mask when declared, full-matrix mask otherwise.

    一维操作数（特征值向量）没有三角区域可言：triangle 只在二维以上生效，此处
    一律返回全选中 mask，判据自身按声明的 triangle 处理输入矩阵的镜像重建。
    """
    if triangle in TRIANGLES and len(shape) >= 2:
        return triangle_mask(triangle, shape)
    return np.ones(shape, dtype=bool)


def _adjoint(matrix):
    return matrix.conj().T if np.iscomplexobj(matrix) else matrix.T


def _comparison_array(values):
    """Keep differences and magnitudes of finite 32-bit components in range."""
    array = np.asarray(values)
    if array.dtype == np.complex64:
        return array.astype(np.complex128)
    return array.astype(np.int64) if array.dtype == np.int32 else array


def elementwise_errors(actual, reference, mask):
    """MERE / MARE over the compared triangle (diagnostics by default)."""
    actual = _comparison_array(actual)
    reference = _comparison_array(reference)
    delta = np.abs(actual[mask] - reference[mask])
    if delta.size == 0:
        return 0.0, 0.0
    scale = np.abs(reference[mask])
    floor = float(np.finfo(np.float32).tiny)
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
    selected = np.where(mask, np.asarray(original, dtype=work), 0)
    selected = selected + (_adjoint(selected) - np.diag(np.diagonal(selected)))
    kept = np.where(mask, np.asarray(factor, dtype=work), 0)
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


def _lu_work_dtype(values):
    """Widen LU matrices to a float64/complex128 working dtype for the diff."""
    return np.complex128 if np.iscomplexobj(values) else np.float64


def lu_product(factors):
    """Rebuild ``L@U`` from packed LU: unit-diagonal strict lower times upper part.

    乘积保持**存储 dtype**（float32/complex64）计算，与存量 ``getrf_verify_utils.gemm``
    逐字等价：溢出的 ``L@U`` 在设备 dtype 下得到 inf/NaN 并被判负，若先转 float64 会
    把这层保护抹掉（issue #703/#781 口径）。
    """
    matrix = np.asarray(factors)
    rows, columns = matrix.shape
    order = min(rows, columns)
    lower = np.tril(matrix[:, :order], -1)
    diagonal = np.arange(order)
    lower[diagonal, diagonal] = 1.0
    return lower @ np.triu(matrix[:order, :])


def _pivot_permutation(pivots, rows, columns):
    """Row permutation applied by LAPACK one-based ipiv; invalid entry is fatal.

    旧 verify 对越界主元抛 ValueError（issue #459/#601 口径）：框架把异常转成
    判定失败并附原因，避免单个脏主元把整轮冒烟变成堆栈。
    """
    values = np.asarray(pivots).reshape(-1)
    order = min(rows, columns)
    if values.size != order:
        raise ValueError(f"invalid pivot count: {values.size}, expected {order}")
    permutation = np.arange(rows)
    for index, value in enumerate(values):
        pivot = int(value)
        if not index + 1 <= pivot <= rows:
            raise ValueError(
                f"invalid pivot at index {index}: {pivot}, expected [{index + 1}, {rows}]"
            )
        permutation[[index, pivot - 1]] = permutation[[pivot - 1, index]]
    return permutation


def lu_residual(factors, pivots, original, rtol, mismatch_rate=0.0):
    """LU backward gate: ``|P·A − L@U| <= rtol * |P·A|`` with a mismatch budget.

    判据与 getrf 族存量 ``verify_result.py`` 同源：主元来自设备输出（LU 主元序列由
    实现决定，无法与 CPU 逐元素对齐），参考为 0 的位置退化为绝对误差以免打印 inf
    （issue #703）。非有限因子同样计入失配，全零输入不再享有「0−0=0」的假通过。
    """
    work = _lu_work_dtype(factors)
    factor_view = np.asarray(factors)
    original_view = np.asarray(original)
    rows, columns = factor_view.shape
    count = int(rows * columns)
    finite_ok = bool(np.isfinite(original_view).all()) and bool(
        np.isfinite(factor_view).all()
    )
    detail = {
        "relative_threshold": float(rtol),
        "mismatch_limit": float(mismatch_rate),
        "pivots_valid": True,
        "finite": finite_ok,
    }
    if not count:
        detail.update({"reason": "empty LU matrix", "mismatch_rate": 1.0})
        return False, detail
    try:
        permutation = _pivot_permutation(pivots, rows, columns)
    except ValueError as error:
        detail.update(
            {"pivots_valid": False, "reason": str(error), "mismatch_rate": 1.0}
        )
        return False, detail
    product = lu_product(factor_view)
    # 乘积非有限（设备 dtype 下溢出的 L·U）属硬失败：NaN 的 ``ratio > rtol`` 恒为
    # False，既不能计入占比预算也不能放行（对齐存量 "Non-finite LU product" 判负）。
    product_finite = bool(np.isfinite(product).all())
    if not product_finite:
        detail.update({"mismatch_rate": 1.0, "reason": "non-finite LU product"})
        return False, detail
    # 逐元素差在加宽 dtype 下取模：float32 复数的实部/虚部组合幅度可超 FLT_MAX。
    reference = np.asarray(original_view, dtype=work)[permutation]
    product = np.asarray(product, dtype=work)
    difference = np.abs(reference - product)
    scale = np.abs(reference)
    ratio = np.divide(difference, scale, out=difference.copy(), where=scale > 0)
    mismatched = ratio > float(rtol)
    rate = float(np.count_nonzero(mismatched)) / count
    detail.update(
        {
            "reference_scale": float(np.max(scale)) if scale.size else 0.0,
            "mismatch_rate": rate,
            "max_ratio": float(np.max(ratio)) if ratio.size else 0.0,
            "product_finite": product_finite,
            "finite": finite_ok and product_finite,
        }
    )
    return bool(finite_ok and product_finite and rate <= float(mismatch_rate)), detail


def _stacked_matrices(values):
    """View a 2-D matrix operand as a single block so batched and plain share one loop."""
    view = np.asarray(values)
    if view.ndim == 2:
        return view[np.newaxis]
    return view


def inverse_residual(actual, original, rtol, atol, mismatch_rate=0.0):
    """Inverse gate: ``A @ Ainv ≈ I`` elementwise with a mismatch budget.

    判据与存量 ``verify_utils.verify_inverse`` / ``verify_batched_inverse`` 同源：乘积
    先在加宽 dtype 下累加再回落到存储 dtype（保留设备 dtype 溢出成 inf/NaN 的判负
    保护），参考为单位阵。非有限的输入或输出、非有限的乘积、以及整块全零的逆输出
    槽位都直接判负，不计入 ``mismatch_rate`` 预算（issue #699/#703 口径）：否则一整个
    未写出的 batch 槽位可能被占比掩盖成假通过。
    """
    matrices = _stacked_matrices(actual)
    sources = _stacked_matrices(original)
    count = int(matrices.size)
    detail = {
        "relative_threshold": float(rtol),
        "absolute_threshold": float(atol),
        "mismatch_limit": float(mismatch_rate),
        "batch_count": int(matrices.shape[0]),
    }
    if matrices.shape != sources.shape:
        detail.update(
            {"reason": "input and inverse shapes differ", "mismatch_rate": 1.0}
        )
        return False, detail
    if not count:
        detail.update({"reason": "empty inverse matrix", "mismatch_rate": 1.0})
        return False, detail
    if int(matrices.shape[-1]) != int(matrices.shape[-2]):
        detail.update(
            {
                "reason": "the inverse product needs square matrices",
                "mismatch_rate": 1.0,
            }
        )
        return False, detail
    if not bool(np.isfinite(sources).all()) or not bool(np.isfinite(matrices).all()):
        detail.update(
            {
                "finite": False,
                "mismatch_rate": 1.0,
                "reason": "non-finite input or inverse output",
            }
        )
        return False, detail
    identity = np.eye(int(matrices.shape[-1]), dtype=np.asarray(actual).dtype).reshape(
        -1
    )
    total_different = 0
    for index in range(int(matrices.shape[0])):
        block = matrices[index]
        if not np.any(block):
            detail.update(
                {
                    "finite": True,
                    "mismatch_rate": 1.0,
                    "zero_output_batch": index,
                    "reason": "zero inverse output cannot pass accuracy verification",
                }
            )
            return False, detail
        product = inverse_product(sources[index], block).reshape(-1)
        if not np.isfinite(product).all():
            detail.update(
                {
                    "finite": False,
                    "mismatch_rate": 1.0,
                    "non_finite_product_batch": index,
                    "reason": "non-finite inverse product",
                }
            )
            return False, detail
        close = np.isclose(product, identity, rtol=float(rtol), atol=float(atol))
        total_different += int(np.count_nonzero(~close))
    rate = float(total_different) / count
    detail.update(
        {"mismatch_rate": rate, "mismatched_elements": total_different, "finite": True}
    )
    return bool(rate <= float(mismatch_rate)), detail


def _ulp(value, real_dtype):
    """Spacing of the storage element's real axis at ``|value|`` (legacy ``ulp_f32``)."""
    abs_value = real_dtype(np.abs(real_dtype(value)))
    if not np.isfinite(abs_value):
        return real_dtype(np.inf)
    with np.errstate(over="ignore"):
        spacing = np.spacing(abs_value)
    if np.isinf(spacing):
        # The largest finite value has no finite successor; use its grid predecessor.
        spacing = abs_value - np.nextafter(abs_value, real_dtype(0))
    return real_dtype(spacing)


def _qr_hard_limit(anchor_abs, ulp_factor, floor, real_dtype):
    """ULP anchored hard limit: ``max(floor, ulp_factor*ULP(1), ulp_factor*ULP(|anchor|))``."""
    limit = np.float64(floor)
    limit = max(limit, np.float64(ulp_factor) * np.float64(_ulp(1.0, real_dtype)))
    if np.isfinite(anchor_abs):
        limit = max(
            limit, np.float64(ulp_factor) * np.float64(_ulp(anchor_abs, real_dtype))
        )
    return np.float64(limit)


def _matrix_one_norm(matrix):
    """Matrix one-norm (max column absolute sum), matching LAPACK ``LANGE('1')``."""
    abs_matrix = np.abs(np.asarray(matrix))
    if abs_matrix.size == 0:
        return 0.0
    return float(np.max(np.sum(abs_matrix.astype(np.float64), axis=0)))


def _lapack_module():
    """Import ``scipy.linalg.lapack`` lazily; ``None`` when SciPy is unavailable."""
    try:
        from scipy.linalg import lapack
    except ImportError:  # pragma: no cover - depends on the host environment
        return None
    return lapack


def build_unitary_q(factors, aux, storage_dtype_name):
    """Rebuild the economy Q (m x k) from device compact factors and tau via LAPACK.

    与存量 cgeqrf verify 同源：优先单精度复数 ``cungqr``，缺失时退回双精度
    ``zungqr`` 再回落存储 dtype。lapack 不可用或 info 非零返回 ``None``（判负）。
    """
    lapack = _lapack_module()
    if lapack is None:
        return None
    dtype = np.complex64 if storage_dtype_name == "complex64" else np.complex128
    matrix = np.asarray(factors, dtype=dtype)
    tau = np.asarray(aux, dtype=dtype).reshape(-1)
    rows, columns = matrix.shape
    order = min(rows, columns)
    qr_for_q = np.asfortranarray(matrix[:, :order], dtype=dtype)
    tau_for_q = np.asarray(tau[:order], dtype=dtype)
    try:
        provider = lapack.cungqr if dtype == np.complex64 else lapack.zungqr
    except AttributeError:
        return None
    try:
        q_matrix, _work, info = provider(qr_for_q, tau_for_q)
    except Exception:  # noqa: BLE001 - LAPACK 封装的任何异常都按构造失败处理
        return None
    if info != 0:
        return None
    return q_matrix


def dqrt01_ratio(original, q_matrix, upper, eps):
    """``||R - Q^H A||_1 / (m * ||A||_1 * eps)``（legacy 同名函数的逐字口径）。"""
    if q_matrix is None or upper is None:
        return None
    qh_a = q_matrix.conj().T @ original
    residual = upper - qh_a
    rows = original.shape[0]
    denominator = np.float64(rows) * _matrix_one_norm(original) * np.float64(eps)
    residual_norm = _matrix_one_norm(residual)
    if denominator == 0:
        return 0.0 if residual_norm == 0 else float("inf")
    return float(np.float64(residual_norm) / denominator)


def cpu_dqrt01_ratio(original, eps):
    """Same ratio for the CPU reference factorization; ``None`` when LAPACK is absent."""
    lapack = _lapack_module()
    if lapack is None:
        return None
    try:
        provider = lapack.cgeqrf
    except AttributeError:
        return None
    reference = np.asfortranarray(np.asarray(original).copy())
    try:
        qr, tau, _work, info = provider(reference)
    except Exception:  # noqa: BLE001
        return None
    if info != 0:
        return None
    order = min(reference.shape)
    q_cpu = build_unitary_q(qr, tau, np.asarray(qr).dtype.name)
    return dqrt01_ratio(np.asarray(original), q_cpu, np.triu(qr[:order, :]), eps)


def qr_residual(factors, tau, original, accuracy=None):
    """QR backward gate: DQRT01 residual, ``Q @ R = A`` reconstruction and unitarity.

    判据与存量 ``tests/cgeqrf/data/verify_result.py`` 同源（严格度不变）：复数
    Householder 相位不唯一，因此只后向判定，不比 R / Householder / tau 的元素。
    三条硬判据全部成立才通过：

    1. DQRT01：``ratio <= min(cap, max(factor * ratio_cpu, floor))``，``ratio_cpu``
       取不到时按 1 计算（与 legacy 的警告分支一致）。
    2. 重构：最大绝对误差须在 ULP 锚定硬限内；逐元素 ``atol + rtol*|A|`` 通过率
       低于 ``1 - mismatch_rate`` 时，还要 Frobenius 范数判据兜底失败。
    3. 正交性：``max|Q^H Q - I| <= ortho_tol``。
    """
    accuracy = dict(accuracy or {})
    actual = np.asarray(factors)
    source = np.asarray(original)
    storage = actual.dtype.name
    if storage not in _ULP_REAL:
        raise ValueError(f"unsupported qr_residual dtype {storage!r}")
    if actual.shape != source.shape or actual.ndim != 2:
        raise ValueError(
            f"qr_residual needs matching 2-D matrices, got {actual.shape} vs {source.shape}"
        )
    real_dtype = _ULP_REAL[storage]
    rows, columns = actual.shape
    order = min(rows, columns)
    tau_values = np.asarray(tau, dtype=actual.dtype).reshape(-1)
    detail = {"qr_rows": int(rows), "qr_cols": int(columns), "qr_order": int(order)}
    finite_ok = bool(np.isfinite(actual).all()) and bool(np.isfinite(source).all())
    finite_ok = (
        finite_ok
        and bool(tau_values.size == order)
        and bool(np.isfinite(tau_values).all())
    )
    detail["finite"] = finite_ok
    if not finite_ok:
        detail.update(
            {
                "reason": "non-finite factor, tau size mismatch (expected "
                f"{order}, got {tau_values.size}) or non-finite input"
            }
        )
        return False, detail

    eps = float(accuracy.get("eps", 2.0**-24))
    upper = np.triu(actual[:order, :])
    q_matrix = build_unitary_q(actual, tau_values, storage)
    if q_matrix is None:
        detail["reason"] = "LAPACK cungqr/zungqr unavailable or failed to build Q"
        return False, detail

    ratio = dqrt01_ratio(source, q_matrix, upper, eps)
    ratio_cpu = cpu_dqrt01_ratio(source, eps)
    factor = float(accuracy.get("dqrt01_factor", 10.0))
    floor = float(accuracy.get("dqrt01_floor", 10.0))
    cap = float(accuracy.get("dqrt01_cap", 30.0))
    reference_ratio = 1.0 if ratio_cpu is None else float(ratio_cpu)
    dqrt01_limit = min(cap, max(factor * reference_ratio, floor))
    dqrt01_ok = ratio is not None and ratio <= dqrt01_limit
    detail.update(
        {
            "dqrt01_ratio": ratio,
            "dqrt01_ratio_cpu": ratio_cpu,
            "dqrt01_limit": dqrt01_limit,
            "dqrt01_passed": bool(dqrt01_ok),
        }
    )

    reconstruction = q_matrix @ upper
    diff = source - reconstruction
    abs_err = np.abs(diff)
    max_abs_err = float(np.max(abs_err)) if abs_err.size else 0.0
    max_index = int(np.argmax(abs_err)) if abs_err.size else 0
    limit = _qr_hard_limit(
        float(np.abs(source).reshape(-1)[max_index]),
        float(accuracy.get("ulp_factor", 32.0)),
        float(accuracy.get("hard_limit_floor", 1e-2)),
        real_dtype,
    )
    tolerance = np.float64(accuracy.get("atol", 2.0**-13)) + np.float64(
        accuracy.get("rtol", 2.0**-13)
    ) * np.abs(source)
    passed_elements = abs_err <= tolerance
    pass_ratio = (
        float(np.count_nonzero(passed_elements)) / passed_elements.size
        if passed_elements.size
        else 0.0
    )
    norm_ok = bool(
        np.linalg.norm(diff, ord="fro")
        <= float(np.sqrt(np.sum(np.square(tolerance.astype(np.float64)))))
    )
    rate = 1.0 - pass_ratio
    reconstruction_ok = bool(
        max_abs_err <= float(limit)
        and (rate <= float(accuracy.get("mismatch_rate", 0.01)) or norm_ok)
    )
    detail.update(
        {
            "max_abs_reconstruction_error": max_abs_err,
            "reconstruction_hard_limit": float(limit),
            "mismatch_rate": rate,
            "mismatch_limit": float(accuracy.get("mismatch_rate", 0.01)),
            "norm_gate_passed": norm_ok,
            "reconstruction_passed": reconstruction_ok,
        }
    )

    ortho_tol = float(accuracy.get("ortho_tol", 1e-4))
    if order == 0:
        ortho_error, ortho_ok = 0.0, True
    else:
        gram = q_matrix.conj().T @ q_matrix
        ortho_error = float(np.max(np.abs(gram - np.eye(order, dtype=gram.dtype))))
        ortho_ok = bool(ortho_error <= ortho_tol)
    detail.update(
        {
            "orthogonality_error": ortho_error,
            "orthogonality_limit": ortho_tol,
            "orthogonality_passed": ortho_ok,
        }
    )

    passed = bool(dqrt01_ok and reconstruction_ok and ortho_ok)
    if not passed:
        failing = [
            name
            for name, gate in (
                ("dqrt01", dqrt01_ok),
                ("reconstruction", reconstruction_ok),
                ("orthogonality", ortho_ok),
            )
            if not gate
        ]
        detail["reason"] = "qr_residual gate(s) exceeded: " + ", ".join(failing)
    return passed, detail


# 正交性偏差按列分块精确计算（与存量 cheevj verify 同口径）：全矩阵 Gram 的工作区是
# O(n^2)，n>1024 时按 256 列分块，既控内存又保留 max|VᴴV − I| 的精确 max 语义。
_ORTHO_BLOCK = 256


def reconstruct_hermitian(matrix, triangle):
    """Rebuild the full Hermitian matrix from the stored triangle (conj mirror).

    对角元只取实部（Hermitian 矩阵对角必为实数），与存量 ``reconstruct_hermitian_from_uplo``
    一致；镜像若丢了共轭，还原出的矩阵对称而非 Hermitian，残差判据会把精确特征基判负。
    """
    full = np.array(matrix, copy=True)
    order = int(full.shape[0])
    diagonal = np.diag_indices(order)
    full[diagonal] = full[diagonal].real
    if triangle == "upper":
        rows, columns = np.triu_indices(order, 1)
        full[columns, rows] = np.conj(full[rows, columns])
    else:
        rows, columns = np.tril_indices(order, -1)
        full[columns, rows] = np.conj(full[rows, columns])
    return full


def apply_hermitian(matrix, vectors, matrix_kind):
    """Multiply ``A @ V`` exploiting the declared matrix structure (legacy parity).

    结构化路径只在矩阵确实具有该结构时启用（逐条核验），否则回落到直乘，与存量
    ``apply_hermitian`` 的探测逻辑一致：diagonal/identity 走逐行缩放、
    repeated/clustered/sparse_2x2 走 2x2 分块、circulant 走 FFT。
    """
    kind = matrix_kind or "random_hermitian"
    order = int(matrix.shape[0])
    if kind in {"diagonal", "identity"}:
        diagonal = np.diag(matrix)
        if np.count_nonzero(matrix) == np.count_nonzero(diagonal):
            return diagonal.reshape(-1, 1) * vectors
    if kind in {"repeated", "clustered", "sparse_2x2"}:
        result = np.empty_like(vectors)
        block_nonzeros = 0
        for first in range(0, order, 2):
            end = min(first + 2, order)
            block = matrix[first:end, first:end]
            block_nonzeros += np.count_nonzero(block)
            result[first:end, :] = block @ vectors[first:end, :]
        if block_nonzeros == np.count_nonzero(matrix):
            return result
    if kind == "circulant":
        first_column = matrix[:, 0]
        if all(
            np.array_equal(matrix[:, column], np.roll(first_column, column))
            for column in range(1, int(matrix.shape[1]))
        ):
            spectrum = np.fft.fft(first_column)
            return np.fft.ifft(
                spectrum.reshape(-1, 1) * np.fft.fft(vectors, axis=0), axis=0
            ).astype(vectors.dtype, copy=False)
    return matrix @ vectors


def orthogonality_error(vectors):
    """``max|VᴴV − I|`` computed in column blocks with O(n·block) workspace.

    非有限值一律返回 inf：内建 max 对 NaN 的比较恒为 False，含 NaN 的基曾被
    本判据误判为完全正交（存量口径 #1023）。列能量单独核验，避免平均化掩盖
    整列归零或重复列。
    """
    order = int(vectors.shape[0])
    for start in range(0, order, _ORTHO_BLOCK):
        if not np.isfinite(vectors[:, start : start + _ORTHO_BLOCK]).all():
            return float("inf")
    worst = 0.0
    for start in range(0, order, _ORTHO_BLOCK):
        end = min(start + _ORTHO_BLOCK, order)
        block = vectors[:, start:end]
        column_energy = np.sum(np.abs(block) ** 2, axis=0)
        column_error = float(np.max(np.abs(column_energy - 1.0)))
        gram = block.conj().T @ vectors
        gram[np.arange(end - start), np.arange(start, end)] -= 1.0
        block_error = float(np.max(np.abs(gram)))
        if not np.isfinite(block_error) or not np.isfinite(column_error):
            return float("inf")
        worst = max(worst, block_error, column_error)
        del gram
    return worst


def eigen_residual(values, reference, original, triangle, vectors=None, accuracy=None):
    """Hermitian eigen-solver gate: ordering, spectrum, residual and unitarity.

    判据与存量 ``tests/cheevj/data/verify_result.py`` 同源（严格度不变），四条硬判据
    全部成立才通过（后两条仅在声明 ``aux`` 特征向量即 jobz=V 时判定）：

    1. 升序：``diff(W) >= -sort_atol``。
    2. 特征值：``|W - golden| <= eigen_atol + eigen_rtol·|golden|``，其中绝对容差随
       golden 整体量级缩放（``min(1, max|golden|)``）——特征值全为 1e-6 量级时固定
       5e-3 比谱本身大三个数量级，任何输出都能通过。
    3. 残差：``‖A·V − V·diag(W)‖_F`` 按 ``‖A‖_F`` 归一（仅零矩阵回落到 1），
       须 ``<= residual_tol``。
    4. 正交性：``max|VᴴV − I| <= ortho_tol``。
    """
    accuracy = dict(accuracy or {})
    output_w = np.asarray(values).reshape(-1)
    golden_w = np.asarray(reference).reshape(-1)
    detail = {"eigen_order": int(output_w.size), "triangle": triangle}
    if output_w.shape != golden_w.shape:
        detail.update(
            {
                "reason": f"eigen spectrum size mismatch: output {output_w.shape} "
                f"vs golden {golden_w.shape}",
            }
        )
        return False, detail
    matrix = reconstruct_hermitian(np.asarray(original), triangle)

    # 特征向量与残差在 FP64 上计算：float32 的 A@V 在 n 较大时会把残差本身抬高到
    # 与 residual_tol 同量级（存量 verify 同样先 astype(complex128)）。
    matrix_wide = matrix.astype(np.complex128, copy=False)
    output_w_wide = output_w.astype(np.float64)
    golden_w_wide = golden_w.astype(np.float64)

    output_finite = bool(np.isfinite(output_w).all())
    golden_finite = bool(np.isfinite(golden_w).all())
    detail["finite"] = output_finite and golden_finite
    if not output_finite:
        detail["reason"] = "non-finite output eigenvalues cannot pass verification"
        return False, detail
    if not golden_finite:
        detail["reason"] = "non-finite reference eigenvalues cannot pass verification"
        return False, detail

    sort_atol = float(accuracy.get("sort_atol", 1e-5))
    sorted_ok = bool(np.all(np.diff(output_w_wide) >= -sort_atol))
    golden_scale = float(np.max(np.abs(golden_w_wide))) if golden_w.size else 0.0
    eigen_atol = float(accuracy.get("eigen_atol", 5e-3)) * min(1.0, golden_scale)
    eigen_rtol = float(accuracy.get("eigen_rtol", 5e-3))
    abs_error = np.abs(output_w_wide - golden_w_wide)
    rel_error = abs_error / np.maximum(np.abs(golden_w_wide), 1.0)
    eigen_ok = bool(
        np.all(abs_error <= eigen_atol + eigen_rtol * np.abs(golden_w_wide))
    )
    detail.update(
        {
            "sorted_ascending": sorted_ok,
            "sort_tolerance": sort_atol,
            "max_eigenvalue_abs_error": float(np.max(abs_error))
            if abs_error.size
            else 0.0,
            "max_eigenvalue_rel_error": float(np.max(rel_error))
            if rel_error.size
            else 0.0,
            "eigen_atol_effective": eigen_atol,
            "eigen_rtol": eigen_rtol,
            "eigenvalues_passed": eigen_ok,
        }
    )

    gates = [("ordering", sorted_ok), ("eigenvalues", eigen_ok)]
    if vectors is None:
        # jobz=N：算子只求特征值，不写特征向量，残差与正交性判据不适用。
        detail["eigenvector_gates"] = "skipped (jobz=N)"
    else:
        vectors_wide = np.asarray(vectors).astype(np.complex128, copy=False)
        residual = apply_hermitian(
            matrix_wide, vectors_wide, accuracy.get("matrix_kind")
        ) - vectors_wide * output_w_wide.reshape(1, -1)
        # 残差按 ‖A‖_F 归一，仅零矩阵回落到 1：此前 max(‖A‖_F, 1.0) 在 ‖A‖_F<1 时
        # 把容差放大 1/‖A‖_F（1e-6 量级的矩阵旋转 1.2 rad 的错误特征向量也能通过）。
        matrix_norm = float(np.linalg.norm(matrix_wide, ord="fro"))
        residual_norm = float(
            np.linalg.norm(residual, ord="fro")
            / (matrix_norm if matrix_norm > 0 else 1.0)
        )
        residual_tol = float(accuracy.get("residual_tol", 1e-2))
        residual_ok = bool(np.isfinite(residual_norm) and residual_norm <= residual_tol)
        ortho_tol = float(accuracy.get("ortho_tol", 1e-2))
        orthogonal_norm = orthogonality_error(vectors_wide)
        ortho_ok = bool(orthogonal_norm <= ortho_tol)
        detail.update(
            {
                "eigenvector_residual": residual_norm,
                "residual_tolerance": residual_tol,
                "residual_passed": residual_ok,
                "orthogonality_error": orthogonal_norm,
                "orthogonality_tolerance": ortho_tol,
                "orthogonality_passed": ortho_ok,
            }
        )
        gates.extend([("residual", residual_ok), ("orthogonality", ortho_ok)])

    passed = bool(all(gate for _, gate in gates))
    if not passed:
        detail["reason"] = "eigen_residual gate(s) exceeded: " + ", ".join(
            name for name, gate in gates if not gate
        )
    return passed, detail


def pivot_range(pivots, original):
    """Every one-based pivot must stay within ``[i + 1, rows]`` of the source matrix."""
    values = np.asarray(pivots).reshape(-1)
    rows = int(np.shape(original)[0])
    detail = {"pivot_count": int(values.size), "pivot_rows": rows}
    if values.size == 0:
        detail.update({"reason": "no pivots declared", "pivots_valid": False})
        return False, detail
    order = min(np.shape(original))
    if values.size != order:
        detail.update(
            {
                "pivots_valid": False,
                "reason": f"invalid pivot count: {values.size}, expected {order}",
            }
        )
        return False, detail
    expected = np.arange(1, values.size + 1)
    inside = (values >= expected) & (values <= rows)
    invalid = int(np.count_nonzero(~inside))
    detail.update(
        {
            "pivots_valid": invalid == 0,
            "invalid_pivot_count": invalid,
            "mismatch_rate": invalid / float(values.size),
        }
    )
    if invalid:
        first = int(np.flatnonzero(~inside)[0])
        detail["reason"] = (
            f"invalid pivot at index {first}: {int(values[first])}, "
            f"expected [{first + 1}, {rows}]"
        )
    return invalid == 0, detail


def _diagonal_positive(kept, mask):
    """Cholesky factors need a strictly positive real diagonal on the kept triangle."""
    if kept.ndim < 2:
        return False, 0.0
    diagonal = np.diagonal(kept, axis1=-2, axis2=-1)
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
    finite_ok = bool(np.isfinite(reference_view[mask]).all()) and bool(
        np.isfinite(actual_view[mask]).all()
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
    strategy,
    name,
    triangle,
    original,
    actual,
    reference,
    accuracy,
    pivots=None,
    aux=None,
):
    """Run one declared accuracy strategy and return ``(passed, detail)``."""
    if strategy == "eigen_residual":
        if original is None:
            raise ValueError(
                f"output {name!r}: eigen_residual accuracy needs the declared input "
                "matrix (the Hermitian operand the solver reads)"
            )
        if reference is None:
            raise ValueError(
                f"output {name!r}: eigen_residual accuracy needs a golden spectrum"
            )
        if triangle not in TRIANGLES:
            raise ValueError(
                f"output {name!r}: eigen_residual needs the declared input triangle "
                "('lower' or 'upper') to rebuild the Hermitian matrix"
            )
        return eigen_residual(
            actual,
            reference,
            original,
            triangle,
            None if aux is None else np.asarray(aux),
            accuracy,
        )
    if strategy == "qr_residual":
        if original is None:
            raise ValueError(
                f"output {name!r}: qr_residual accuracy needs the declared input matrix"
            )
        if aux is None:
            raise ValueError(
                f"output {name!r}: qr_residual accuracy needs the declared 'aux' "
                "operand (the device tau vector)"
            )
        return qr_residual(actual, aux, original, accuracy)
    if strategy == "inverse_residual":
        if original is None:
            raise ValueError(
                f"output {name!r}: inverse_residual accuracy needs the declared input matrix"
            )
        return inverse_residual(
            actual,
            original,
            accuracy.get("rtol"),
            accuracy.get("atol"),
            accuracy.get("mismatch_rate", 0.0),
        )
    if strategy == "lu_residual":
        if original is None:
            raise ValueError(
                f"output {name!r}: lu_residual accuracy needs the declared input matrix"
            )
        if pivots is None:
            raise ValueError(
                f"output {name!r}: lu_residual accuracy needs the device pivot operand "
                "declared via 'pivots'"
            )
        return lu_residual(
            actual,
            pivots,
            original,
            accuracy.get("rtol"),
            accuracy.get("mismatch_rate", 0.0),
        )
    if strategy == "pivot":
        if original is None:
            raise ValueError(
                f"output {name!r}: pivot accuracy needs the declared input matrix "
                "for the one-based row bound"
            )
        return pivot_range(actual, original)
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


def compare_operand(
    operand, actual, reference, original=None, accuracy=None, pivots=None, aux=None
):
    """Compare one declared output operand; returns ``(passed, detail)``.

    ``accuracy`` 为 ``cases.resolve_accuracy`` 的解析结果（策略 + 阈值 + dtype
    默认值合并）；缺失即报错——精度标准必须在 cases.json 中声明。
    ``pivots`` 仅 ``lu_residual`` 使用：设备写出的主元数组。
    ``aux`` 仅 ``qr_residual`` 使用：设备写出的 tau 向量。
    """
    name = operand.get("name", "operand")
    accuracy = dict(accuracy or {})
    strategy = accuracy.get("strategy")
    if strategy not in STRATEGY_NAMES:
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
        strategy,
        name,
        triangle,
        original,
        actual,
        reference,
        accuracy,
        pivots,
        aux,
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
