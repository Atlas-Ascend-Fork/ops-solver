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
- ``qr_residual``：QR 后向判据，按存储 dtype 分流。复数（对应 cgeqrf 存量
  ``data/verify_result.py``）——设备紧凑因子与 ``aux`` 声明的 tau 经 LAPACK cungqr 构造
  Q，同时要求 DQRT01 残差 ``||R - Q^H A||_1 / (m·‖A‖₁·eps) <= min(cap,
  max(factor·ratio_cpu, floor))``、重构 ``Q·R ≈ A``（混合容差通过率 + ULP 锚定硬限，范数
  判据兜底）与正交性 ``max|Q^H Q - I| <= ortho_tol``；复数 Householder 相位不唯一，不做
  逐元素比对。实数（批次 6 sgeqrf，对应 ``tests/sgeqrf/sgeqrf_test.cpp`` 的 SQRT01）——
  **只判单门** ``ratio <= max(5·ratio_cpu, 0.1)`` 且**不封顶**，重构与正交性两道门不适用
  （legacy 未要求，迁移不新增判据）。
- ``q_unitary_residual``：显式 Q 的正交性判据（批次 6 sorgqr、批次 7 cungqr，对应 SQRT02）——
  ``||I - QᵀQ||₁ / (m·eps) <= max(5·ratio_cpu, 1.5)``，复数使用 Qᴴ，分母固定取行数 m；
  ``ratio_cpu`` 用同一份因子与 ``aux``（tau）经 LAPACK org2r/ung2r 现场重建的 CPU Q 实测。
  复数 Q 还须与同反射子 CPU Q 匹配（rtol=2e-4、atol=3e-5），拒绝无关酉矩阵。
- ``ormqr_backward_residual``：乘法后向判据（批次 6 sormqr、批次 7 cunmqr，对应 SQRT03）——
  ``ratio = ||op2 - op1||₁ / (nq·‖C‖₁·eps) <= max(5·ratio_cpu, 0.1)``。op1 为被测设备输出，
  op2 由**同一测试二进制内设备 sorgqr/cungqr 生成的显式 Q**（内联 ``unitary_q`` 辅助操作数）与
  C 相乘，复数 trans=C 使用共轭转置；``ratio_cpu`` 为纯 CPU 链路（逐反射子施加 vs CPU
  org2r/ung2r + 矩阵乘）的实测值。``side``/``trans`` 取用例标量，``factors`` 引用第二份输入
  （Householder 因子 A）。
- ``gels_backward_residual``：CCgels 后向判据（批次 7）——方阵逐 RHS 取最大残差，超定问题
  使用法方程残差；``input`` 引用 A，``rhs`` 引用原 B，``rhs_output`` 是独立回读的设备 B
  文件且不得与 X 同名，B 必须逐位不变。CPU cgels 只用于计算 ratio_cpu。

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
    "q_unitary_residual",
    "ormqr_backward_residual",
    "gels_backward_residual",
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
# QR 族判据的 LAPACK eps 分母按存储元素单精度取：与 tests/utils/qr_test_utils.h 的
# kEpsF32（2^-24）逐字一致，实数与复数单精度共用同一 eps（SQRT01/02/03 与 DQRT01 同口径）。
_QR_EPSILON = {
    "float32": 2.0**-24,
    "complex64": 2.0**-24,
    "float64": 2.0**-53,
    "complex128": 2.0**-53,
}
# 实数 SQRT01 判据（tests/sgeqrf/sgeqrf_test.cpp）：阈值 max(5·ratio_cpu, 0.1)，无上限截断。
# 复数 DQRT01（cgeqrf 存量 verify）则是 min(30, max(10·ratio_cpu, 10))；两者按 dtype 分流，
# 缺省 dqrt01_cap=None 表示不封顶（保持实数 legacy 的严格度，不引入新增上限）。
_REAL_QR_DQRT01 = {"factor": 5.0, "floor": 0.1, "cap": None}
_COMPLEX_QR_DQRT01 = {"factor": 10.0, "floor": 10.0, "cap": 30.0}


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
    if array.dtype == np.float32:
        return array.astype(np.float64)
    if array.dtype == np.complex64:
        return array.astype(np.complex128)
    return array.astype(np.int64) if array.dtype == np.int32 else array


def elementwise_errors(actual, reference, mask):
    """MERE / MARE over the compared triangle (diagnostics by default)."""
    floor_dtype = (
        np.float64 if np.asarray(reference).dtype == np.float64 else np.float32
    )
    actual = _comparison_array(actual)
    reference = _comparison_array(reference)
    delta = np.abs(actual[mask] - reference[mask])
    if delta.size == 0:
        return 0.0, 0.0
    scale = np.abs(reference[mask])
    floor = float(np.finfo(floor_dtype).tiny)
    mere = float(np.max(delta / np.maximum(scale, floor)))
    mare = float(np.max(delta)) / max(float(np.max(scale)), floor)
    return mere, mare


def _scaled_one_norm(matrix, scale):
    if np.iscomplexobj(matrix):
        # Divide components before taking the magnitude, including for subnormals.
        magnitudes = np.hypot(matrix.real / scale, matrix.imag / scale)
    else:
        magnitudes = np.abs(matrix / scale)
    return float(np.linalg.norm(magnitudes, 1))


def cholesky_residual(original, factor, triangle, limit=16.0):
    """Backward-stable Cholesky gate restricted to the selected triangle."""
    shape = np.shape(factor)
    if len(shape) != 2 or shape[0] != shape[1] or np.shape(original) != shape:
        return False, {
            "reason": "Cholesky needs matching square input and factor matrices"
        }
    epsilon = _EPSILON.get(np.asarray(factor).dtype.name)
    if epsilon is None:
        raise ValueError(f"unsupported comparison dtype {np.asarray(factor).dtype}")
    work = np.result_type(np.asarray(original).dtype, factor.dtype, np.float64)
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
    # A column sum can overflow even when every entry is finite. Use the same
    # scale for both norms so their ratio retains the original normalization.
    normalized = float("inf")
    if finite_ok:
        scale = max(
            np.max(np.abs(selected.real), initial=0),
            np.max(np.abs(selected.imag), initial=0),
            np.max(np.abs(residual.real), initial=0),
            np.max(np.abs(residual.imag), initial=0),
        )
        if 0 < scale < float("inf"):
            matrix_norm = _scaled_one_norm(selected, scale)
            if matrix_norm > 0:
                normalized = (
                    _scaled_one_norm(residual, scale)
                    / matrix_norm
                    / (factor.shape[0] * epsilon)
                )
    passed = bool(finite_ok and diagonal_ok and normalized <= limit)
    return passed, {
        "normalized_residual": normalized,
        "residual_limit": float(limit),
        "max_abs_residual": float(np.max(np.abs(residual))) if residual.size else 0.0,
        "diagonal_positive_real": diagonal_ok,
        "finite": finite_ok,
    }


def lu_product(factors):
    """Reconstruct packed LU with the same rounding as the standalone verifier."""
    from getrf_verify_utils import gemm

    return gemm(factors)


def _pivot_permutation(pivots, rows, columns):
    """Row permutation applied by LAPACK one-based ipiv; invalid entry is fatal.

    旧 verify 对越界主元抛 ValueError（issue #459/#601 口径）：框架把异常转成
    判定失败并附原因，避免单个脏主元把整轮冒烟变成堆栈。
    """
    values = np.asarray(pivots).reshape(-1)
    if not np.issubdtype(values.dtype, np.integer):
        raise ValueError("pivot indices must have an integer dtype")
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
    factor_view = np.asarray(factors)
    original_view = np.asarray(original)
    if factor_view.ndim != 2 or original_view.shape != factor_view.shape:
        return False, {"reason": "LU needs matching input and factor matrices"}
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
    work = np.result_type(original_view.dtype, factor_view.dtype, np.float64)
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
    未写出的 batch 槽位可能被占比掩盖成假通过。``mismatch_rate`` 预算按单个矩阵独立
    判定（issue #1245 口径）：任一批次矩阵的超差占比超预算即整体判负并指出批次索引，
    避免大批次平均把单个错误矩阵稀释成假通过；detail 中的整体 ``mismatch_rate`` 为
    全批次聚合值，仅作信息输出。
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
    # 向量操作数能通过 cases.load 的校验，但求逆乘积对向量没有定义
    if matrices.ndim < 2:
        detail.update(
            {
                "reason": "the inverse product needs matrix operands, not vectors",
                "mismatch_rate": 1.0,
            }
        )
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
        different = int(np.count_nonzero(~close))
        block_rate = float(different) / product.size
        if block_rate > float(mismatch_rate):
            detail.update(
                {
                    "mismatch_rate": block_rate,
                    "mismatched_elements": different,
                    "mismatch_batch": index,
                    "finite": True,
                    "reason": "batch exceeds the per-matrix mismatch budget",
                }
            )
            return False, detail
        total_different += different
    rate = float(total_different) / count
    detail.update(
        {"mismatch_rate": rate, "mismatched_elements": total_different, "finite": True}
    )
    return True, detail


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
    abs_matrix = np.abs(_comparison_array(matrix))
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


def build_unitary_q(factors, aux, storage_dtype_name, reflectors=None):
    """Rebuild the economy Q (m x k) from device compact factors and tau via LAPACK.

    复数与存量 cgeqrf verify 同源：优先单精度 ``cungqr``，缺失时退回双精度
    ``zungqr`` 再回落存储 dtype；实数（批次 6）走 ``sorgqr`` / ``dorgqr``。
    lapack 不可用或 info 非零返回 ``None``（判负）。

    ``reflectors`` 指定反射子个数 k：默认 min(m, n)（sgeqrf 全部因子），sorgqr
    场景只重建前 k 个反射子（对齐 LAPACK org2r 的 k 语义），第 k..n-1 列补单位
    阵对应列。k=0 时 Q 即单位阵前 n 列，反射子无关。
    """
    lapack = _lapack_module()
    if lapack is None:
        return None
    if storage_dtype_name == "complex64":
        dtype, provider_name = np.complex64, "cungqr"
    elif storage_dtype_name == "complex128":
        dtype, provider_name = np.complex128, "zungqr"
    elif storage_dtype_name == "float32":
        dtype, provider_name = np.float32, "sorgqr"
    elif storage_dtype_name == "float64":
        dtype, provider_name = np.float64, "dorgqr"
    else:
        return None
    matrix = np.asarray(factors, dtype=dtype)
    tau = np.asarray(aux, dtype=dtype).reshape(-1)
    rows, columns = matrix.shape
    order = min(rows, columns)
    k = order if reflectors is None else int(reflectors)
    if k < 0 or k > order:
        return None
    qr_for_q = np.asfortranarray(matrix[:, :order], dtype=dtype)
    tau_for_q = np.ascontiguousarray(tau[:k], dtype=dtype)
    try:
        provider = getattr(lapack, provider_name)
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
    denominator = (np.float64(rows) * np.float64(eps)) * _matrix_one_norm(original)
    if not np.isfinite(denominator):
        return float("nan")
    residual_norm = _matrix_one_norm(residual)
    if denominator == 0:
        return 0.0 if residual_norm == 0 else float("inf")
    return float(np.float64(residual_norm) / denominator)


def cpu_dqrt01_ratio(original, eps):
    """Same ratio for the CPU reference factorization; ``None`` when LAPACK is absent.

    实数走 LAPACK ``sgeqrf``/``dgeqrf``（批次 6 实数 QR），复数走 ``cgeqrf``/``zgeqrf``；
    比值定义与设备侧完全一致（同一 eps 归一化），供 ``ratio_cpu`` 现场实测下界使用。
    """
    lapack = _lapack_module()
    if lapack is None:
        return None
    source = np.asarray(original)
    if source.dtype.name in ("float32", "float64"):
        provider_name = "sgeqrf" if source.dtype == np.float32 else "dgeqrf"
    else:
        provider_name = "cgeqrf" if source.dtype == np.complex64 else "zgeqrf"
    try:
        provider = getattr(lapack, provider_name)
    except AttributeError:
        return None
    reference = np.asfortranarray(source.copy())
    try:
        qr, tau, _work, info = provider(reference)
    except Exception:  # noqa: BLE001
        return None
    if info != 0:
        return None
    order = min(reference.shape)
    q_cpu = build_unitary_q(qr, tau, np.asarray(qr).dtype.name)
    return dqrt01_ratio(source, q_cpu, np.triu(qr[:order, :]), eps)


def _qr_reconstruction_metrics(source, q_matrix, upper, real_dtype, accuracy):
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
    mismatches = passed_elements.size - np.count_nonzero(passed_elements)
    rate = mismatches / passed_elements.size if passed_elements.size else 1.0
    norm_ok = bool(
        np.hypot.reduce(np.abs(_comparison_array(diff)), axis=None)
        <= np.hypot.reduce(tolerance, axis=None, dtype=np.float64)
    )
    reconstruction_ok = bool(
        max_abs_err <= float(limit)
        and (rate <= float(accuracy.get("mismatch_rate", 0.01)) or norm_ok)
    )
    return {
        "max_abs_reconstruction_error": max_abs_err,
        "reconstruction_hard_limit": float(limit),
        "mismatch_rate": rate,
        "mismatch_limit": float(accuracy.get("mismatch_rate", 0.01)),
        "norm_gate_passed": norm_ok,
        "reconstruction_passed": reconstruction_ok,
    }


def _qr_orthogonality_metrics(q_matrix, order, accuracy):
    ortho_tol = float(accuracy.get("ortho_tol", 1e-4))
    if order == 0:
        ortho_error, ortho_ok = 0.0, True
    else:
        gram = q_matrix.conj().T @ q_matrix
        ortho_error = float(np.max(np.abs(gram - np.eye(order, dtype=gram.dtype))))
        ortho_ok = bool(ortho_error <= ortho_tol)
    return {
        "orthogonality_error": ortho_error,
        "orthogonality_limit": ortho_tol,
        "orthogonality_passed": ortho_ok,
    }


def qr_residual(factors, tau, original, accuracy=None):
    """QR backward gate: DQRT01 residual, ``Q @ R = A`` reconstruction and unitarity.

    复数与存量 ``tests/cgeqrf/data/verify_result.py`` 同源（严格度不变）：复数
    Householder 相位不唯一，因此只后向判定，不比 R / Householder / tau 的元素。
    复数三条硬判据全部成立才通过：

    1. DQRT01：``ratio <= min(cap, max(factor * ratio_cpu, floor))``，``ratio_cpu``
       取不到时按 1 计算（与 legacy 的警告分支一致）。
    2. 重构：最大绝对误差须在 ULP 锚定硬限内；逐元素 ``atol + rtol*|A|`` 通过率
       低于 ``1 - mismatch_rate`` 时，还要 Frobenius 范数判据兜底失败。
    3. 正交性：``max|Q^H Q - I| <= ortho_tol``。

    实数（批次 6 sgeqrf）沿用 SQRT01 单门 ``ratio <= max(5*ratio_cpu, 0.1)``，
    不额外启用重构/正交性判据（legacy 没有这两道门），threshold cap 不封顶。
    dtype 分流在 compare/cases 两层一致，严格度与 legacy 完全对齐。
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
    rows, columns = actual.shape
    order = min(rows, columns)
    real_mode = storage in ("float32", "float64")
    if np.isrealobj(actual) and np.any(np.imag(tau)):
        return False, {"reason": "real QR requires real tau"}
    tau_values = np.asarray(tau, dtype=actual.dtype).reshape(-1)
    detail = {
        "qr_rows": int(rows),
        "qr_cols": int(columns),
        "qr_order": int(order),
        "qr_dtype": storage,
    }
    finite_ok = bool(np.isfinite(actual).all()) and bool(np.isfinite(source).all())
    finite_ok = (
        finite_ok
        and bool(tau_values.size == order)
        and bool(np.isfinite(tau_values).all())
    )
    detail["finite"] = finite_ok
    if not finite_ok:
        detail["reason"] = (
            "non-finite factor, tau size mismatch (expected "
            f"{order}, got {tau_values.size}) or non-finite input"
        )
        return False, detail

    eps = float(accuracy.get("eps", _QR_EPSILON.get(storage, 2.0**-24)))
    upper = np.triu(actual[:order, :])
    q_matrix = build_unitary_q(actual, tau_values, storage)
    if q_matrix is None:
        detail["reason"] = (
            "LAPACK sorgqr/dorgqr unavailable or failed to build Q"
            if real_mode
            else "LAPACK cungqr/zungqr unavailable or failed to build Q"
        )
        return False, detail

    return _qr_verdict(source, q_matrix, upper, eps, accuracy, detail, real_mode)


def _qr_verdict(source, q_matrix, upper, eps, accuracy, detail, real_mode):
    ratio = dqrt01_ratio(source, q_matrix, upper, eps)
    ratio_cpu = cpu_dqrt01_ratio(source, eps)
    if real_mode:
        factor = float(accuracy.get("dqrt01_factor", _REAL_QR_DQRT01["factor"]))
        floor = float(accuracy.get("dqrt01_floor", _REAL_QR_DQRT01["floor"]))
        cap = accuracy.get("dqrt01_cap", _REAL_QR_DQRT01["cap"])
    else:
        factor = float(accuracy.get("dqrt01_factor", _COMPLEX_QR_DQRT01["factor"]))
        floor = float(accuracy.get("dqrt01_floor", _COMPLEX_QR_DQRT01["floor"]))
        cap = accuracy.get("dqrt01_cap", _COMPLEX_QR_DQRT01["cap"])
    reference_ratio = 1.0 if ratio_cpu is None else float(ratio_cpu)
    dqrt01_limit = max(factor * reference_ratio, floor)
    if cap is not None:
        dqrt01_limit = min(float(cap), dqrt01_limit)
    dqrt01_ok = (
        ratio is not None
        and np.isfinite(ratio)
        and np.isfinite(reference_ratio)
        and ratio <= dqrt01_limit
    )
    detail.update(
        {
            "dqrt01_ratio": ratio,
            "dqrt01_ratio_cpu": ratio_cpu,
            "dqrt01_limit": dqrt01_limit,
            "dqrt01_passed": bool(dqrt01_ok),
        }
    )
    if real_mode:
        # 实数 SQRT01 单门；重构与正交性为复数专属，legacy sgeqrf 未要求
        passed = bool(dqrt01_ok)
        if not passed:
            detail["reason"] = "qr_residual gate(s) exceeded: dqrt01"
        return passed, detail

    real_dtype = _ULP_REAL[upper.dtype.name]
    order = upper.shape[0]
    detail.update(
        _qr_reconstruction_metrics(source, q_matrix, upper, real_dtype, accuracy)
    )
    detail.update(_qr_orthogonality_metrics(q_matrix, order, accuracy))
    failing = [
        name
        for name in ("dqrt01", "reconstruction", "orthogonality")
        if not detail.get(f"{name}_passed", False)
    ]
    if failing:
        detail["reason"] = "qr_residual gate(s) exceeded: " + ", ".join(failing)
    return not failing, detail


def _unitary_gram(q_matrix):
    """Return Q.T@Q for real Q and Q.H@Q for complex Q."""
    return (
        q_matrix.conj().T @ q_matrix
        if np.iscomplexobj(q_matrix)
        else q_matrix.T @ q_matrix
    )


def _qrt02_ratio(q_matrix, eps, max_cols=0):
    """``||I - Q^T Q||_1 / (m * eps)`` —— SQRT02（legacy sorgqr Sqrt02 逐字口径）。

    分母固定取行数 m（不是 I 的维度 n）。列数超过 ``max_cols`` 时等步长抽样，
    被抽到的列是精确的，所以得到真 1-范数的下界（超阈一定真失败）。返回
    ``(ratio, exact)``。
    """
    rows, columns = q_matrix.shape
    step = (
        ((columns + max_cols - 1) // max_cols)
        if max_cols > 0 and columns > max_cols
        else 1
    )
    gram = _unitary_gram(q_matrix)
    residual = np.eye(columns, dtype=gram.dtype) - gram
    # 抽样只影响范数估计，未抽样列中的溢出也必须判负。
    if not np.isfinite(residual).all():
        return float("inf"), step == 1
    worst = 0.0
    for col in range(0, columns, step):
        # 逐列绝对值求和 = 该列的 1-范数（与 OrthColumnSum 同构）
        col_sum = float(np.sum(np.abs(_comparison_array(residual[:, col]))))
        if not np.isfinite(col_sum):
            return float("inf"), step == 1
        worst = max(worst, col_sum)
    denominator = float(rows) * float(eps)
    if not np.isfinite(denominator):
        return float("inf"), step == 1
    ratio = (
        worst / denominator
        if denominator != 0
        else (0.0 if worst == 0 else float("inf"))
    )
    return ratio, step == 1


def q_unitary_residual(q_matrix, aux, factors, accuracy=None):
    """SQRT02 unitary gate（legacy sorgqr）：``||I - Q^T Q||_1 / (m*eps) <= max(5*ratio_cpu, 1.5)``。

    设备输出已是显式 Q（sorgqr 的 m x n 输出），因此只对输出 Q 判正交性；``ratio_cpu``
    用同一份 (v, tau) 的 CPU org2r 现场实测，与 legacy ``OrgqrVerify`` 同源。非有限 Q /
    tau 尺寸越界 / 无法重建 CPU Q 均直接判负。

    tau 的期望长度取 ``min(m, n, len(tau))``：sorgqr 允许 k 小于矩阵阶数（只重建前 k
    个反射子，其余列由 org2r 置为单位阵列），故此处不能像 ``qr_residual`` 那样按
    ``min(m, n)`` 强制校验 tau 长度，否则 k < n 的合法声明会被误判。
    """
    accuracy = dict(accuracy or {})
    actual = np.asarray(q_matrix)
    fac = np.asarray(factors)
    if np.isrealobj(actual) and np.any(np.imag(aux)):
        return False, {"reason": "real QR requires real tau"}
    tau = np.asarray(aux, dtype=actual.dtype).reshape(-1)
    storage = actual.dtype.name
    if storage not in _ULP_REAL:
        raise ValueError(
            f"q_unitary_residual expects a real/complex Q, got {storage!r}"
        )
    if actual.ndim != 2:
        return False, {"reason": f"expected a Q matrix, got shape {actual.shape}"}
    rows, columns = actual.shape
    if columns > rows:
        return False, {
            "reason": f"Q cannot have more columns than rows: {actual.shape}"
        }
    k = int(tau.size)
    detail = {
        "q_rows": int(rows),
        "q_cols": int(columns),
        "q_reflectors": k,
    }
    if not np.isfinite(actual).all() or not np.isfinite(tau).all():
        detail.update({"finite": False, "reason": "non-finite Q output or tau"})
        return False, detail
    if fac.shape != actual.shape:
        detail["reason"] = f"factor shape {fac.shape} != Q shape {actual.shape}"
        return False, detail
    if k > min(rows, columns):
        detail["reason"] = (
            f"tau length {k} exceeds the reflector bound min(m, n) = {min(rows, columns)}"
        )
        return False, detail
    eps = float(accuracy.get("eps", _QR_EPSILON.get(storage, 2.0**-24)))
    max_cols = int(accuracy.get("max_cols", 0) or 0)
    if (
        np.isrealobj(actual)
        and np.iscomplexobj(fac)
        and np.any(np.tril(fac[:, :k].imag, -1))
    ):
        return False, {"reason": "real Q requires real Householder factors"}
    ratio, exact = _qrt02_ratio(actual, eps, max_cols)
    q_cpu = build_unitary_q(fac, tau, storage, reflectors=k)
    if q_cpu is None:
        detail["reason"] = "LAPACK sorgqr/dorgqr unavailable or failed to rebuild CPU Q"
        return False, detail
    ratio_cpu, _ = _qrt02_ratio(q_cpu, eps, max_cols)
    if not np.isfinite(ratio) or not np.isfinite(ratio_cpu):
        detail.update({"finite": False, "reason": "non-finite SQRT02 residual"})
        return False, detail
    factor = float(accuracy.get("unitary_factor", 5.0))
    floor = float(accuracy.get("unitary_floor", 1.5))
    limit = max(factor * ratio_cpu, floor)
    passed = bool(ratio <= limit)
    detail.update(
        {
            "finite": True,
            "unitary_ratio": ratio,
            "unitary_ratio_cpu": ratio_cpu,
            "unitary_limit": limit,
            "exact": exact,
        }
    )
    reflector_match = True
    if np.iscomplexobj(actual):
        # A unitary matrix unrelated to the supplied reflectors must not pass.
        reflector_match = bool(
            np.allclose(actual, q_cpu, rtol=2e-4, atol=3e-5, equal_nan=False)
        )
    passed = bool(ratio <= limit) and reflector_match
    detail.update({"same_reflectors": reflector_match})
    if not passed:
        detail["reason"] = (
            "q_unitary_residual gate exceeded: sqrt02"
            if ratio > limit
            else "Q output does not match the supplied complex reflectors"
        )
    return passed, detail


def _complex_householder_apply(factors, tau, side, trans, c_matrix):
    """Apply complex Householder reflectors with LAPACK, including conjugation."""
    lapack = _lapack_module()
    if lapack is None or trans not in ("N", "C"):
        return None
    storage = np.asarray(factors).dtype.name
    provider_name = "cunmqr" if storage == "complex64" else "zunmqr"
    try:
        provider = getattr(lapack, provider_name)
        args = (
            b"L" if side == "L" else b"R",
            b"N" if trans == "N" else b"C",
            np.asfortranarray(factors),
            np.ascontiguousarray(tau),
            np.asfortranarray(c_matrix),
        )
        _result, work, info = provider(*args, -1)
        if info != 0:
            return None
        result, _work, info = provider(*args, int(work[0].real))
    except (AttributeError, TypeError, ValueError):
        return None
    return result if info == 0 else None


def _apply_reflector_left(c, v, i, ti, nq):
    """左乘单反射子（legacy 口径）：每列 w = C[i, :] + v[1:]·C[i+1:, :]，
    C[i:, col] -= ti*w*v。"""
    n_cols = c.shape[1]
    tail = i + 1
    for col in range(n_cols):
        w = float(c[i, col]) + float(v[1:] @ c[tail:nq, col])
        f = ti * w
        c[i, col] -= f
        c[tail:nq, col] -= f * v[1:]


def _apply_reflector_right(c, fac, i, ti, nq):
    """右乘单反射子（legacy 口径）：每行 w = C[:, i] + Σ_{c=i+1} v_c·C[:, c]，
    C[:, i] -= ti*w；C[:, c] -= ti*w*v_c。"""
    n_rows = c.shape[0]
    for row in range(n_rows):
        w = float(c[row, i])
        for cc in range(i + 1, nq):
            w += float(fac[cc, i]) * float(c[row, cc])
        f = ti * w
        c[row, i] -= f
        for cc in range(i + 1, nq):
            c[row, cc] -= f * float(fac[cc, i])


def apply_householder_reflectors(factors, tau, side, trans, c_matrix):
    """Apply k Householder reflectors to C（legacy OrmqrCpu 逐字口径）。

    side="L": op(Q)*C（C 为 m x n，Q 为 m 阶）；side="R": C*op(Q)（Q 为 n 阶）。
    trans="N" 施加 Q，否则施加 Q^T。左乘时 trans→forward，右乘时相反（legacy 口径）。
    返回新矩阵，不修改入参。
    """
    if np.iscomplexobj(c_matrix) or np.iscomplexobj(factors):
        return _complex_householder_apply(factors, tau, side, trans, c_matrix)
    c = np.array(c_matrix, copy=True)
    m, n = c.shape
    is_left = side == "L"
    nq = m if is_left else n
    k = int(tau.size)
    forward = trans != "N" if is_left else trans == "N"
    fac = np.asarray(factors)
    for t in range(k):
        i = t if forward else (k - 1 - t)
        ti = float(tau[i])
        if ti == 0.0:
            continue
        # v_i: 第 i 个分量隐含为 1，下方取 A(i+1:nq-1, i)
        v = np.ones(nq - i, dtype=c.dtype)
        v[1:] = fac[i + 1 : nq, i]
        if is_left:
            _apply_reflector_left(c, v, i, ti, nq)
        else:
            _apply_reflector_right(c, fac, i, ti, nq)
    return c


def _explicit_q(factors, tau, nq):
    """Build the explicit nq x nq Q from Householder factors via LAPACK orgqr（legacy 口径）。"""
    fac = np.asarray(factors)
    storage = fac.dtype.name
    k = int(tau.size)
    # orgqr 的 A 输入为 nq x nq（列 k 之外补单位阵对应列由 orgqr 处理）
    packed = np.zeros((nq, nq), dtype=fac.dtype)
    packed[:, :k] = fac[:nq, :k]
    return build_unitary_q(packed, tau, storage, reflectors=k)


def _sqrt03_ratio(error, scaled_norm, eps):
    # Divide in stages so multiplying a tiny nonzero norm by eps cannot underflow.
    if scaled_norm == 0 or eps == 0:
        return 0.0 if error == 0 else float("inf")
    return (error / scaled_norm) / eps


def ormqr_backward_residual(
    op1, factors, aux, c_original, side, trans, q_device, accuracy=None
):
    """SQRT03 multiplication backward gate（legacy sormqr）。

    ``ratio = ||op2 - op1||_1 / (nq*||C||_1*eps)``，其中 op1 为被测设备输出，
    op2 = 同一份 (v, tau) 经设备 sorgqr 显式 Q 相乘（fp32 下乘，照 LAPACK sqrt03
    用 sgemm 的口径）。nq 为 op(Q) 阶数（side=L 取 m、side=R 取 n）。阈值
    ``max(5*ratio_cpu, 0.1)``，ratio_cpu 为纯 CPU 链路（CPU 施加反射子 vs CPU org2r
    + 矩阵乘）的实测值。非有限 op1 / 显式 Q / 形状不符直接判负。
    """
    accuracy = dict(accuracy or {})
    actual = np.asarray(op1)
    c0 = np.asarray(c_original)
    if np.isrealobj(actual) and np.any(np.imag(aux)):
        return False, {"reason": "real QR requires real tau"}
    tau = np.asarray(aux, dtype=actual.dtype).reshape(-1)
    fac = np.asarray(factors)
    storage = actual.dtype.name
    if storage not in _ULP_REAL:
        raise ValueError(
            f"ormqr_backward_residual expects a real/complex dtype, got {storage!r}"
        )
    is_left = side == "L"
    if actual.ndim != 2:
        return False, {"reason": f"expected a product matrix, got shape {actual.shape}"}
    m, n = actual.shape
    nq = m if is_left else n
    detail = {"side": side, "trans": trans, "nq": int(nq), "k": int(tau.size)}
    if c0.shape != actual.shape:
        detail["reason"] = f"C shape {c0.shape} != op1 shape {actual.shape}"
        return False, detail
    if not np.isfinite(actual).all():
        detail.update({"finite": False, "reason": "non-finite op1 output"})
        return False, detail
    if not np.isfinite(fac).all() or not np.isfinite(tau).all():
        detail.update(
            {"finite": False, "reason": "non-finite Householder factors or tau"}
        )
        return False, detail
    eps = float(accuracy.get("eps", _QR_EPSILON.get(storage, 2.0**-24)))
    max_cols = int(accuracy.get("max_cols", 0) or 0)
    if not np.isfinite(c0).all():
        detail.update({"finite": False, "reason": "non-finite input C"})
        return False, detail
    norm_c = _matrix_one_norm(c0)
    q_device = np.asarray(q_device)
    if q_device.shape != (nq, nq) or q_device.dtype != actual.dtype:
        detail["reason"] = f"device Q must have shape {(nq, nq)} and dtype {storage}"
        return False, detail
    if not np.isfinite(q_device).all():
        detail.update({"finite": False, "reason": "non-finite device explicit Q"})
        return False, detail
    if tau.size > nq:
        detail["reason"] = f"tau length {tau.size} exceeds Q order {nq}"
        return False, detail
    if fac.ndim != 2 or fac.shape[0] < nq or fac.shape[1] < tau.size:
        detail["reason"] = (
            f"Householder factor shape {fac.shape} must be at least {(nq, tau.size)}"
        )
        return False, detail
    q_matrix = _explicit_q(fac, tau, nq)
    if q_matrix is None:
        detail["reason"] = "LAPACK orgqr failed to rebuild CPU reference Q"
        return False, detail
    # 被测 op2 使用设备 Q；ratio_cpu 的 op2 则使用同数据的 CPU org2r Q。
    q_op = _adjoint(q_device) if trans != "N" else q_device
    op2 = (q_op @ c0) if is_left else (c0 @ q_op)
    q_op_cpu = _adjoint(q_matrix) if trans != "N" else q_matrix
    op2_cpu = (q_op_cpu @ c0) if is_left else (c0 @ q_op_cpu)
    # SQRT03：列 1-范数最大值（max_cols>0 时等步长抽样，得真范数下界）
    step = ((n + max_cols - 1) // max_cols) if max_cols > 0 and n > max_cols else 1
    diff = _comparison_array(op2 - actual)
    if not np.isfinite(diff).all():
        detail.update({"finite": False, "reason": "non-finite SQRT03 residual"})
        return False, detail
    worst = 0.0
    for col in range(0, n, step):
        worst = max(worst, float(np.sum(np.abs(diff[:, col]), dtype=np.float64)))
    scaled_norm = float(nq) * norm_c
    if not np.isfinite(scaled_norm * eps):
        detail.update({"finite": False, "reason": "non-finite SQRT03 denominator"})
        return False, detail
    ratio = _sqrt03_ratio(worst, scaled_norm, eps)
    # ratio_cpu：纯 CPU 链路 op1_cpu = 逐反射子施加，op2_cpu = 显式 Q 相乘
    op1_cpu = apply_householder_reflectors(fac, tau, side, trans, c0)
    if op1_cpu is None:
        detail["reason"] = "LAPACK unmqr failed to rebuild CPU reference output"
        return False, detail
    diff_cpu = _comparison_array(op2_cpu - op1_cpu)
    if not np.isfinite(diff_cpu).all():
        detail.update({"finite": False, "reason": "non-finite CPU SQRT03 residual"})
        return False, detail
    worst_cpu = 0.0
    for col in range(0, n, step):
        worst_cpu = max(
            worst_cpu, float(np.sum(np.abs(diff_cpu[:, col]), dtype=np.float64))
        )
    ratio_cpu = _sqrt03_ratio(worst_cpu, scaled_norm, eps)
    if not np.isfinite(ratio) or not np.isfinite(ratio_cpu):
        detail.update({"finite": False, "reason": "non-finite SQRT03 ratio"})
        return False, detail
    factor = float(accuracy.get("multiply_factor", 5.0))
    floor = float(accuracy.get("multiply_floor", 0.1))
    limit = max(factor * ratio_cpu, floor)
    passed = bool(ratio <= limit)
    detail.update(
        {
            "finite": True,
            "multiply_ratio": ratio,
            "multiply_ratio_cpu": ratio_cpu,
            "multiply_limit": limit,
            "exact": step == 1,
        }
    )
    if not passed:
        detail["reason"] = "ormqr_backward_residual gate exceeded: sqrt03"
    return passed, detail


def _gels_safe_ratio(numerator, denominator):
    """Return a finite-safe backward ratio without hiding an overflow."""
    if not np.isfinite(numerator) or not np.isfinite(denominator):
        return float("inf")
    if denominator == 0:
        return 0.0 if numerator == 0 else float("inf")
    return float(numerator / denominator)


def _scale_gels_blocks(*blocks):
    """Scale complex work arrays in place by a shared power of two."""
    largest = max(
        np.max(np.abs(part), initial=0.0)
        for block in blocks
        for part in (block.real, block.imag)
    )
    _, exponent = np.frexp(largest)
    for block in blocks:
        np.ldexp(block.real, -exponent, out=block.real)
        np.ldexp(block.imag, -exponent, out=block.imag)


def _gels_backward_ratio(solution, source, right, eps):
    """Compute the official square/normal-equation ratio for one solution."""
    m, n = source.shape
    a64 = source.astype(np.complex128)
    b64 = right.astype(np.complex128)
    x64 = np.asarray(solution).astype(np.complex128)
    residual = b64 - a64 @ x64
    if m == n:
        ratios = []
        for column in range(right.shape[1]):
            numerator = _matrix_one_norm(residual[:, [column]])
            denominator = (
                m * _matrix_one_norm(a64) * _matrix_one_norm(x64[:, [column]]) * eps
            )
            ratios.append(_gels_safe_ratio(numerator, denominator))
        return max(ratios, default=0.0)
    # The scales cancel between ||R^H A|| and ||A|| ||B|| when R and B
    # share a scale. Apply them before either product can overflow or underflow.
    _scale_gels_blocks(a64)
    _scale_gels_blocks(b64, residual)
    numerator = _matrix_one_norm(residual.conj().T @ a64)
    denominator = (
        _matrix_one_norm(a64) * _matrix_one_norm(b64) * max(m, n, right.shape[1]) * eps
    )
    return _gels_safe_ratio(numerator, denominator)


def _gels_lapack_reference(storage, source, right, detail):
    """Run LAPACK cgels/zgels on (source, right)，返回 CPU 最小二乘解（前 n 行）。

    LAPACK 不可用或求解失败时填 ``detail["reason"]`` 并返回 None。
    """
    lapack = _lapack_module()
    if lapack is None:
        detail["reason"] = "LAPACK cgels unavailable"
        return None
    provider_name = "cgels" if storage == "complex64" else "zgels"
    reference = None
    try:
        provider = getattr(lapack, provider_name)
        _b_ref, reference, info = provider(
            np.asfortranarray(source), np.asfortranarray(right)
        )
    except (AttributeError, TypeError, ValueError):
        reference = None
    if reference is None or info != 0:
        detail["reason"] = "LAPACK cgels failed to rebuild the CPU reference"
        return None
    return reference


def _gels_gate_detail(actual, source, right, reference, accuracy):
    """计算方阵/超定两档的后向残差与阈值，返回 (passed, detail 增量)。

    方阵取逐列后向残差最大值，超定取法方程残差；阈值 ``max(factor*ratio_cpu,
    floor)``，factor/floor 可被 accuracy 覆盖（方阵 5.0/0.015，超定 10.0/0.0）。
    """
    n = source.shape[1]
    eps = float(accuracy.get("eps", _QR_EPSILON.get(source.dtype.name, 2.0**-24)))
    ratio = _gels_backward_ratio(actual, source, right, eps)
    ratio_cpu = _gels_backward_ratio(reference[:n], source, right, eps)
    square = source.shape[0] == n
    factor = float(accuracy.get("gels_factor", 5.0 if square else 10.0))
    floor = float(accuracy.get("gels_floor", 0.015 if square else 0.0))
    limit = max(factor * ratio_cpu, floor)
    detail = {
        "gels_kind": "square" if square else "overdetermined",
        "gels_ratio": ratio,
        "gels_ratio_cpu": ratio_cpu,
        "gels_limit": limit,
    }
    return bool(
        np.isfinite(ratio_cpu) and np.isfinite(ratio) and ratio <= limit
    ), detail


def gels_backward_residual(x_matrix, original, rhs, rhs_after, accuracy=None):
    """CCgels backward gate, preserving the official square/least-squares split.

    Square systems use the largest per-column backward residual. Overdetermined
    systems use the normal-equation residual. The device B output must remain
    bit-identical to its input; the CPU cgels result is used only for ratio_cpu.
    """
    accuracy = dict(accuracy or {})
    actual = np.asarray(x_matrix)
    source = np.asarray(original)
    right = np.asarray(rhs)
    right_after = np.asarray(rhs_after)
    storage = actual.dtype.name
    if storage not in ("complex64", "complex128"):
        raise ValueError(
            f"gels_backward_residual expects complex64/128, got {storage!r}"
        )
    detail = {"gels_dtype": storage}
    if source.ndim != 2 or right.ndim != 2 or right.shape[0] != source.shape[0]:
        detail["reason"] = "CCgels requires A and B with shapes (m, n) and (m, nrhs)"
        return False, detail
    m, n = source.shape
    expected_shapes = ((n, right.shape[1]), right.shape)
    if actual.shape != expected_shapes[0] or right_after.shape != expected_shapes[1]:
        detail.update(
            {
                "finite": False,
                "reason": "CCgels X or B output shape does not match its declaration",
            }
        )
        return False, detail
    finite = all(
        np.isfinite(value).all() for value in (actual, source, right, right_after)
    )
    b_unchanged = right_after.tobytes() == right.tobytes()
    detail.update({"finite": bool(finite), "b_unchanged": b_unchanged})
    if not finite:
        detail["reason"] = "non-finite CCgels input, X or B output"
        return False, detail
    if not b_unchanged:
        detail["reason"] = "CCgels modified its input B"
        return False, detail
    reference = _gels_lapack_reference(storage, source, right, detail)
    if reference is None:
        return False, detail

    passed, gate = _gels_gate_detail(actual, source, right, reference, accuracy)
    detail.update(gate)
    if not passed:
        detail["reason"] = "gels_backward_residual gate exceeded"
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


def _relative_frobenius(residual, matrix):
    """Use a common scale so squaring small or large entries stays in range."""
    scale = float(np.max(np.abs(matrix), initial=0))
    if scale == 0:
        return float(np.linalg.norm(residual, ord="fro"))
    if not np.isfinite(scale):
        return float("nan")
    return float(
        np.linalg.norm(np.abs(residual) / scale, ord="fro")
        / np.linalg.norm(np.abs(matrix) / scale, ord="fro")
    )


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


def _nonfinite_eigen_input(matrix, output, reference):
    if not np.isfinite(matrix).all():
        return "non-finite Hermitian input"
    if not np.isfinite(output).all():
        return "non-finite output eigenvalues cannot pass verification"
    if not np.isfinite(reference).all():
        return "non-finite reference eigenvalues cannot pass verification"
    return None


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
    expected = (output_w.size, output_w.size)
    if np.shape(original) != expected or (
        vectors is not None and np.shape(vectors) != expected
    ):
        detail["reason"] = f"input and eigenvector matrices must have shape {expected}"
        return False, detail
    matrix = reconstruct_hermitian(np.asarray(original), triangle)

    # 特征向量与残差在 FP64 上计算：float32 的 A@V 在 n 较大时会把残差本身抬高到
    # 与 residual_tol 同量级（存量 verify 同样先 astype(complex128)）。
    matrix_wide = matrix.astype(np.complex128, copy=False)
    if np.any(output_w.imag) or np.any(golden_w.imag):
        detail["reason"] = "Hermitian eigenvalues must be real"
        return False, detail
    output_w_wide = output_w.real.astype(np.float64)
    golden_w_wide = golden_w.real.astype(np.float64)

    reason = _nonfinite_eigen_input(matrix, output_w, golden_w)
    detail["finite"] = reason is None
    if reason:
        detail["reason"] = reason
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
        residual_norm = _relative_frobenius(residual, matrix_wide)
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
    if np.ndim(original) != 2:
        return False, {"pivots_valid": False, "reason": "pivot check needs a matrix"}
    rows = int(np.shape(original)[0])
    detail = {"pivot_count": int(values.size), "pivot_rows": rows}
    if not np.issubdtype(values.dtype, np.integer):
        return False, {
            **detail,
            "reason": "pivot indices must have an integer dtype",
            "pivots_valid": False,
        }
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
    scale = np.max(np.abs(kept), axis=(-2, -1), where=mask, initial=0)
    ok = bool(np.all(np.real(diagonal) > 0)) and bool(
        np.all(np.abs(np.imag(diagonal)) <= scale[..., None] * 1e-4)
    )
    return ok, float(np.max(scale))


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
    threshold = detail["element_threshold"]
    if np.isinf(threshold) and finite_ok and np.isfinite(scale):
        # Compare in reference units before subtracting opposite-sign extremes.
        actual_view = actual_view / scale
        reference_view = reference_view / scale
        threshold = float(rtol)
    rate, ratio = _threshold_compare(
        actual_view, reference_view, mask, threshold, mismatch_rate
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
    params=None,
):
    """Run one declared accuracy strategy and return ``(passed, detail)``."""
    params = dict(params or {})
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
    if strategy == "q_unitary_residual":
        if original is None:
            raise ValueError(
                f"output {name!r}: q_unitary_residual accuracy needs the declared "
                "input matrix (the Householder factors consumed by orgqr)"
            )
        if aux is None:
            raise ValueError(
                f"output {name!r}: q_unitary_residual accuracy needs the declared 'aux' "
                "operand (the tau vector used to build Q)"
            )
        return q_unitary_residual(actual, aux, original, accuracy)
    if strategy == "ormqr_backward_residual":
        if original is None:
            raise ValueError(
                f"output {name!r}: ormqr_backward_residual accuracy needs the declared "
                "input matrix (the matrix C that op(Q) acts on)"
            )
        if aux is None:
            raise ValueError(
                f"output {name!r}: ormqr_backward_residual accuracy needs the declared 'aux' "
                "operand (the tau vector of the reflectors)"
            )
        # 设备输出 op1 为被测结果，op(Q)·C / C·op(Q) 的 side/trans 来自用例标量声明
        side = str(params.get("side", accuracy.get("side", "L")))
        trans = str(params.get("trans", accuracy.get("trans", "N")))
        if side not in ("L", "R"):
            raise ValueError(
                f"output {name!r}: ormqr_backward_residual side must be 'L' or 'R'"
            )
        if trans not in ("N", "T", "C"):
            raise ValueError(
                f"output {name!r}: ormqr_backward_residual trans must be 'N', 'T' or 'C'"
            )
        # Householder 因子（A）在声明的 'factors' 输入里；未声明时退化为 C 自身形状推断
        fac = params.get("factors")
        if fac is None:
            raise ValueError(
                f"output {name!r}: ormqr_backward_residual needs the declared 'factors' "
                "input (the Householder representation produced by geqrf)"
            )
        q_device = params.get("unitary_q")
        if q_device is None:
            raise ValueError(
                f"output {name!r}: ormqr_backward_residual needs the declared "
                "'unitary_q' operand (the explicit Q from device sorgqr)"
            )
        return ormqr_backward_residual(
            actual, fac, aux, original, side, trans, q_device, accuracy
        )
    if strategy == "gels_backward_residual":
        if original is None:
            raise ValueError(
                f"output {name!r}: gels_backward_residual needs the declared A input"
            )
        rhs = params.get("rhs")
        rhs_after = params.get("rhs_after")
        if rhs is None or rhs_after is None:
            raise ValueError(
                f"output {name!r}: gels_backward_residual needs declared rhs and B readback"
            )
        return gels_backward_residual(actual, original, rhs, rhs_after, accuracy)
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
    operand,
    actual,
    reference,
    original=None,
    accuracy=None,
    pivots=None,
    aux=None,
    params=None,
):
    """Compare one declared output operand; returns ``(passed, detail)``.

    ``accuracy`` 为 ``cases.resolve_accuracy`` 的解析结果（策略 + 阈值 + dtype
    默认值合并）；缺失即报错——精度标准必须在 cases.json 中声明。
    ``pivots`` 仅 ``lu_residual`` 使用：设备写出的主元数组。
    ``aux`` 供 QR 族（qr_residual / q_unitary_residual / ormqr_backward_residual）使用：tau 向量。
    ``params`` 供 ormqr_backward_residual 使用：用例标量（side/trans）与 factors 输入。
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
        params,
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


def _json_value(value):
    """Report non-finite metrics as null without changing the verdict."""
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def as_json(record):
    return json.dumps(_json_value(record), default=str, allow_nan=False)
