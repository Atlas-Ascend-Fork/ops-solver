# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""getrs 系 verify 共享工具：行分块三角求解、向量化精度比对与 trans 多档参考解链（issue #612、#637）"""

import logging
import os
from typing import Callable

import numpy as np

from getrf_verify_utils import first_mismatches
from verify_utils import read_binary_strict

EPS = 1e-3
ERROR_TOL = 1e-4

# 行分块尺寸：块间用整块矩阵乘、块内行推进只读块内数据，
# 避免 8192 规格下每行重读整个 (n, nrhs) 累积矩阵造成的 DRAM 带宽墙
_TRI_BLOCK = 256
# 相对误差分母兜底阈值与失败样本打印条数（与既有口径一致）
_DENOM_FLOOR = 1e-12
_MAX_BAD_PRINT = 32


def resolve_data_dir(sub_dir: str, caller_file: str) -> str:
    """数据目录解析：仓根 cwd 布局优先（make test 入口），否则回退脚本所在 data 目录"""
    cwd_dir = os.path.join(sub_dir, "")
    if os.path.isdir(cwd_dir):
        return cwd_dir
    return os.path.join(os.path.dirname(os.path.abspath(caller_file)), "")


def load_pivots(path: str, n: int) -> np.ndarray:
    """读取 W_gm.bin：1-based 主元契约还原 0-based 供行交换使用，并做越界内容校验。

    内容校验对齐同族 getrf verify 形态（issue #460）：越界值此前抛裸 IndexError，
    0 值经 -1 后为合法负索引静默回绕交换末行、以错误基准误判结果（issue #482）。
    """
    raw_piv = read_binary_strict(path, np.int32, n).reshape(n)
    for i, pivot in enumerate(raw_piv):
        if not (i + 1 <= pivot <= n):
            raise ValueError(
                f"invalid pivot at index {i}: {pivot}, expected [{i + 1}, {n}]"
            )
    return raw_piv - 1


def contract_warning(n: int, nrhs: int, limit: int, doc: str) -> None:
    """接口契约 n、nrhs 上限提示（docs 已文档化且 host 侧已强制）"""
    if n > limit or nrhs > limit:
        logging.warning(
            "warning: n=%d, nrhs=%d exceed the interface contract limit %d (%s).",
            n,
            nrhs,
            limit,
            doc,
        )


def forward_substitution(lu: np.ndarray, b: np.ndarray, piv: np.ndarray) -> np.ndarray:
    """Ly = Pb (前向替换，右端列整体向量化 + 行分块)"""
    n = lu.shape[0]
    y = b.copy()
    if y.ndim == 1:
        y = y.reshape(-1, 1)

    # 应用 pivot（按 LAPACK 顺序逐对行交换，行交换与右端列无关）
    for i, p in enumerate(piv):
        y[[i, p], :] = y[[p, i], :]

    # 解 Ly = Pb：行间数据依赖按块推进，块间整块矩阵乘、块内逐行更新
    # （原双重循环在 n=8192 规格下为小时级纯 Python 耗时，issue #612）
    for i0 in range(0, n, _TRI_BLOCK):
        i1 = min(i0 + _TRI_BLOCK, n)
        if i0:
            y[i0:i1, :] -= lu[i0:i1, :i0] @ y[:i0, :]
        for i in range(i0 + 1, i1):
            y[i, :] -= lu[i, i0:i] @ y[i0:i, :]

    return y


def backward_substitution(lu: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Ux = y (后向替换，右端列整体向量化 + 行分块)"""
    n = lu.shape[0]
    x = y.copy()

    for i1 in range(n, 0, -_TRI_BLOCK):
        i0 = max(i1 - _TRI_BLOCK, 0)
        if i1 < n:
            x[i0:i1, :] -= lu[i0:i1, i1:] @ x[i1:, :]
        for i in range(i1 - 1, i0 - 1, -1):
            j0 = i + 1
            x[i, :] -= lu[i, j0:i1] @ x[j0:i1, :]
            x[i, :] /= lu[i, i]

    return x


def forward_substitution_transposed(
    lu: np.ndarray, b: np.ndarray, conj: bool = False
) -> np.ndarray:
    """解 U^T·w = b（conj=True 时 U^H·w = b），trans≠0 求解链第一步（issue #637）。

    U 上三角存于 lu 上三角区，U^T 为下三角，行前向推进：
    w[i] = (b[i] - Σ_{j<i} U[j,i]·w[j]) / U[i,i]，复数共轭档对中间量取共轭。
    行分块口径与 forward_substitution 一致（issue #612）：块间列块矩阵乘、块内列点积。
    """
    n = lu.shape[0]
    w = b.copy()
    if w.ndim == 1:
        w = w.reshape(-1, 1)

    for i0 in range(0, n, _TRI_BLOCK):
        i1 = min(i0 + _TRI_BLOCK, n)
        if i0:
            block = lu[:i0, i0:i1]
            w[i0:i1, :] -= (np.conj(block) if conj else block).T @ w[:i0, :]
        for i in range(i0, i1):
            if i > i0:
                col = lu[i0:i, i]
                w[i, :] -= (np.conj(col) if conj else col) @ w[i0:i, :]
            w[i, :] /= np.conj(lu[i, i]) if conj else lu[i, i]

    return w


def backward_substitution_transposed(
    lu: np.ndarray, w: np.ndarray, conj: bool = False
) -> np.ndarray:
    """解 L^T·z = w（conj=True 时 L^H·z = w），trans≠0 求解链第二步（issue #637）。

    L 单位下三角存于 lu 严格下三角区，L^T 为上三角，行自底向上回代：
    z[i] = w[i] - Σ_{j>i} L[j,i]·z[j]，单位对角无需除法。
    """
    n = lu.shape[0]
    z = w.copy()

    for i1 in range(n, 0, -_TRI_BLOCK):
        i0 = max(i1 - _TRI_BLOCK, 0)
        if i1 < n:
            block = lu[i1:, i0:i1]
            z[i0:i1, :] -= (np.conj(block) if conj else block).T @ z[i1:, :]
        for i in range(i1 - 1, i0 - 1, -1):
            if i < i1 - 1:
                j0 = i + 1
                col = lu[j0:i1, i]
                z[i, :] -= (np.conj(col) if conj else col) @ z[j0:i1, :]

    return z


def inverse_permutation(z: np.ndarray, piv: np.ndarray) -> np.ndarray:
    """trans≠0 求解后施加 P^T 还原解序（issue #637）：X[σ(i)] = z[i]。

    σ 由主元交换序列对恒等数组逐位交换得到（与 kernel laswp inv=1 的 WtoP 同构），
    按 σ 的 gather 形式与逆序逐对行交换数学等价，且目标下标互不重复。
    """
    perm = np.arange(z.shape[0])
    for i, p in enumerate(piv):
        perm[[i, p]] = perm[[p, i]]
    x = np.empty_like(z)
    x[perm, :] = z
    return x


def solve_lu(
    lu: np.ndarray, b: np.ndarray, piv: np.ndarray, trans: int = 0
) -> np.ndarray:
    """通过 lu 分解求解 Ax=b（trans=0）、A^T·x=b（trans=1）或 A^H·x=b（trans=2，仅复数），
    b 支持 (n,) 或 (n, nrhs)。

    trans≠0 数学链（issue #637）：A = P^T·L·U 时 A^T = U^T·L^T·P，依次解
    U^T·w=b、L^T·z=w，再施加逆置换 X = P^T·z；A^H 链同形并对三角因子取共轭。
    """
    if trans == 0:
        y = forward_substitution(lu, b, piv)
        return backward_substitution(lu, y)
    if trans not in (1, 2):
        raise ValueError(f"unsupported trans: {trans}, expected 0, 1 or 2")
    conj = trans == 2
    w = forward_substitution_transposed(lu, b, conj)
    z = backward_substitution_transposed(lu, w, conj)
    return inverse_permutation(z, piv)


def trans_output_name(trans: int) -> str:
    """trans 档输出文件名：0 档保持既有命名，非零档追加 _trans<t> 后缀（issue #637）"""
    return "X_gm.bin" if trans == 0 else f"X_gm_trans{trans}.bin"


def verify_trans_cases(
    lu: np.ndarray,
    rhs: np.ndarray,
    piv: np.ndarray,
    n: int,
    nrhs: int,
    output_dir: str,
    read_dtype: type,
    trans_list: tuple,
    *,
    require_all: bool = False,
) -> bool:
    """getrs 系多 trans 档系统级比对（issue #637）：逐档读取算子输出并与参考解比对。

    设备测试要求落盘全部档位。Host fixture 可以跳过缺失档，
    不影响其余档位判定，与既有单档 fixture 契约兼容。全部档位输出均缺失时判失败，
    避免算子未产出任何输出（调用失败/提前返回/路径不一致）被静默判过（检视采纳）。
    """
    # Accumulate the Host reference without rounding the intermediate triangular solves.
    reference_dtype = np.result_type(lu.dtype, rhs.dtype, np.float64)
    lu = lu.astype(reference_dtype, copy=False)
    rhs = rhs.astype(reference_dtype, copy=False)
    all_pass = True
    verified = 0
    for trans in trans_list:
        path = os.path.join(output_dir, trans_output_name(trans))
        if not os.path.isfile(path):
            if require_all:
                logging.info("trans=%d required output %s not found.", trans, path)
                return False
            logging.info("trans=%d output %s not found, skipped.", trans, path)
            continue
        verified += 1
        actual = read_binary_strict(path, read_dtype).reshape(n, nrhs)
        if not np.isfinite(actual).all():
            logging.info(
                "trans=%d: Non-finite solution cannot pass accuracy verification.",
                trans,
            )
            return False
        with np.errstate(over="ignore"):
            reference = solve_lu(lu, rhs, piv, trans).astype(read_dtype)
        if not np.isfinite(reference).all():
            logging.info(
                "trans=%d: Non-finite reference solution cannot pass accuracy verification.",
                trans,
            )
            return False
        logging.info("================ verify trans=%d ================", trans)
        if not compare_and_report(reference, actual, n, nrhs):
            all_pass = False
    if verified == 0:
        logging.info(
            "no trans output was compared: %d stage(s) all missing in %s.",
            len(trans_list),
            output_dir,
        )
        return False
    return all_pass


def l1norm(a: np.ndarray) -> float:
    """计算矩阵 L1 范数"""
    return np.max(np.sum(np.abs(a), axis=0))


def _fmt(value) -> str:
    """复数按既有 complex :.4f 形态、实数按 %.4f 输出（% 格式化，规避 W1203）"""
    if np.iscomplexobj(value):
        return "(%.4f%+.4fj)" % (value.real, value.imag)
    return "%.4f" % value


def compare_and_report(x_ref: np.ndarray, x: np.ndarray, n: int, nrhs: int) -> bool:
    """整体向量化比对（eps 双条件口径，issue #612）。

    比对前把两侧提升到 float64：有限的 complex64 分量幅值可超过 FLT_MAX，
    在 float32 下计算绝对/相对误差会溢出为 inf，使本应通过的解被判失败（#528）。
    """
    logging.info("-------------------------------------------------------")
    # 相对误差分母用参考值绝对值，参考值过小时取 1 避免除零
    # Finite complex64 components can have a magnitude above FLT_MAX.
    compare_dtype = np.result_type(x_ref.dtype, x.dtype, np.float64)
    x_ref = x_ref.astype(compare_dtype, copy=False)
    x = x.astype(compare_dtype, copy=False)
    if not (np.isfinite(x_ref).all() and np.isfinite(x).all()):
        logging.info(
            "Non-finite values in reference or actual solution cannot pass accuracy verification."
        )
        return False
    abs_err = np.abs(x_ref - x)
    # 相对误差分母的零值下限跟随参考解整体量级：固定 1e-12 下限在整体解小于
    # 1e-12 时把相对误差压到 1e-15 量级，全零输出会通过双条件判定。
    scale = float(np.max(np.abs(x_ref))) if x_ref.size else 0.0
    if scale == 0:
        # 全零参考解：分母取实数的 1，避免复数 dtype 让 rel_err 变成复数后无法比较。
        denom = np.ones_like(np.abs(x_ref))
    else:
        # 下限只跟随不超过单位量级的参考解；参考解更大时封顶，防止宽动态范围下
        # 小子式元素的相对误差被全局量级压到 EPS 以下而放松判定。
        denom = np.maximum(np.abs(x_ref), _DENOM_FLOOR * min(1.0, scale))
    rel_err = abs_err / denom
    # 绝对误差项随参考解整体量级缩放：getrs 的对角占优输入使 ‖X‖∝1/n，
    # cgetrs n≥512 时 max|X_ref|<EPS，固定 EPS 的绝对项把全零输出判过。
    # 参考解不小于单位量级时口径不变（min(1, scale)），更小时绝对项同比例收紧
    abs_tol = EPS * min(1.0, scale)
    bad = (abs_err > abs_tol) & (rel_err > EPS)
    cnt = int(bad.sum())

    # 失败样本保持既有日志格式，输出前 _MAX_BAD_PRINT 条（原双重循环按 j 外层、i 内层顺序）
    if cnt:
        for i, j in first_mismatches(bad, _MAX_BAD_PRINT):
            logging.info(
                "index: %d, %d, golden: %s, actual: %s, abs_err: %.4f, rel_err: %.4f",
                i,
                j,
                _fmt(x_ref[i, j]),
                _fmt(x[i, j]),
                abs_err[i, j],
                rel_err[i, j],
            )
    logging.info("Wrong Indices: %d, ratio: %.4f", cnt, cnt / (n * nrhs))
    reference_norm = l1norm(x_ref)
    difference_norm = l1norm(x_ref - x)
    if reference_norm > 0:
        logging.info("l1norm diff: %.8f", difference_norm / reference_norm)
    else:
        # 全零参考解（零右端项）时 0/0 会触发 RuntimeWarning 并打印 nan，改为给出绝对差
        logging.info("l1norm diff (zero reference, absolute): %.8f", difference_norm)

    return cnt / (n * nrhs) <= ERROR_TOL


def run_cli(main_fn: Callable[[], bool]) -> int:
    """verify 脚本命令行入口装配：判定未通过或异常返回退出码 1，通过返回 0（文案保持既有）。

    退出码由调用方在主进程入口（__main__ 块）统一 sys.exit 上抛，函数内不直接
    退出进程（G.ERR.11）。
    """
    try:
        res = main_fn()
    except Exception as e:
        logging.info(e)
        return 1
    if not res:
        logging.info("[Failed] Case accuracy verification failed.")
        return 1
    logging.info("[Success] Case accuracy verification passed.")
    return 0
