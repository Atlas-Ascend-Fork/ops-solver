# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Declared smoke cases: load ``tests/<op>/st/cases.json`` and validate the contract.

参考 ops-nn 的 st 组织：用例声明就近放在算子 ``st/`` 目录（golden.py 与其同放），
解析、去重、校验等机制集中在本公共模块（对应 ops-blas ``tests/frame/csv_loader.h``
的角色）。本模块同时定义声明契约（dtype、文件名、架构与精度策略），供 generator /
runner / compare 共用，避免各处解析口径漂移。

顶层结构::

    {
      "profile": "cholesky" | "cli",
      "binary": "{op}_test",            # 可选，执行文件模板（默认 {op}_test）
      "deadline": 180,                  # 可选，单算子冒烟预算（秒）
      "argv": ["{device}"],             # 可选，默认命令行模板
      "requires_arch": ["arch22"],      # 可选，支持的架构标签（arch20/arch22/arch35）
      "accuracy": {"strategy": ...},    # 可选，套件级精度声明（见下）
      "cases": [ {...}, ... ]           # 每个用例必须有唯一 name，可选 smoke 布尔
    }

用例按架构门控使用 ``requires_arch`` 而非具体芯片名：ascend910b 与 ascend910_93 同
属 arch22（dav-2201），ascend950 属 arch35（dav-3510）。算子同时支持两种架构时声明
``["arch22", "arch35"]`` 即可，用例集本身不再按架构分目录。

精度声明（不同算子精度标准不同，必须写明策略；阈值缺省按 dtype 默认表取值）：
顶层 ``accuracy`` 给出套件默认，输出操作数的 ``accuracy`` 逐键覆盖::

    "accuracy": {"strategy": "relative", "rtol": 1e-4, "mismatch_rate": 1e-4}

精度策略：

- ``relative``：逐元素 ``|actual - golden| <= rtol * max|golden|``，允许
  ``mismatch_rate`` 比例失配；需要 ``golden`` 参考文件与 ``triangle``。
- ``absolute``：逐元素 ``|actual - golden| <= atol``（同样支持
  ``mismatch_rate``/``triangle``）；需要 ``golden`` 参考文件。
- ``residual``：后向残差判据——用设备因子在声明三角上重建并与原矩阵比较，按
  ``n * ||A|| * eps`` 归一化后须 ``<= residual_limit``；需要 ``input`` 操作数名。
- ``lu_residual``：LU 后向判据——用设备主元（``pivots`` 引用的 int32 输出）重排
  ``input`` 矩阵得 ``P·A``，与重建的 ``L@U`` 逐元素 ``|P·A - L@U| <= rtol * |P·A|``
  比对，超阈值占比须 ``<= mismatch_rate``；需要 ``input`` 与 ``pivots`` 操作数名。
- ``pivot``：主元范围判据——输出的每个 one-based 主元须落在 ``[i+1, rows]``
  （rows 取自 ``input`` 矩阵行数）；需要 ``input`` 操作数名。
- ``inverse_residual``：求逆后向判据——``input`` 与逆输出逐 batch 相乘（加宽累加后
  回落存储 dtype）与单位阵逐元素 ``isclose(rtol, atol)`` 比对，``mismatch_rate``
  预算按单个矩阵独立判定（#1245）：任一批次矩阵超差占比超预算即整体判负，detail
  的 ``mismatch_batch`` 指出失败批次，整体占比仅作信息输出；非有限输入/输出/乘积
  与整块全零逆输出均直接判负，不计入占比预算；需要 ``input`` 操作数名。shape
  支持 3 元 ``[batch, rows, columns]``。
- ``qr_residual``：QR 后向判据——用设备紧凑因子与 ``aux`` 声明的 tau 经 LAPACK
  orgqr/ungqr 构造 Q。float32 对应 sgeqrf 的 SQRT01 单门：
  ``||R - Q^T A||_1 / (m·‖A‖₁·eps) <= max(5·ratio_cpu, 0.1)``，无 cap；
  complex64/complex128 保留 cgeqrf 的 DQRT01、重构（含 ULP 硬限）和正交性三门。
  复数 Householder 相位不唯一，不做 R / Householder / tau 的逐元素比对；
  需要 ``input`` 操作数名与 ``aux`` 声明。
- ``q_unitary_residual``：sorgqr/cungqr 的正交性门，由 ``input`` 的 Householder
  因子及 ``aux`` 的 tau 构造 CPU 参考，检验
  ``||I - Q^T Q||_1 / (m·eps) <= max(5·ratio_cpu, 1.5)``（复数用 Q^H）；允许 k<n。
  复数还要求设备 Q 与相同反射子构造的 CPU Q 匹配，拒绝无关酉矩阵。
- ``ormqr_backward_residual``：sormqr/cunmqr 的乘法后向门。``input`` 是原 C，
  ``factors`` 引用 Householder A，``aux`` 是 tau，``unitary_q`` 是设备 sorgqr/cungqr
  从同一因子构造的显式 Q；按用例标量 ``side``/``trans`` 比较被测 op1 与设备
  Q 乘法 op2：``||op2-op1||_1/(nq·||C||_1·eps) <= max(5·ratio_cpu, 0.1)``。
  CPU orgqr/ungqr 仅用于 ratio_cpu，设备 Q 不另作独立输出判定。
- ``gels_backward_residual``：ccgels 的后向判据。方阵逐右端项计算残差，超定问题
  使用法方程残差；``rhs`` 引用原 B，``rhs_output`` 指向设备回读 B，必须逐位不变。
  CPU cgels 仅用于 ratio_cpu。
- ``eigen_residual``：Hermitian 特征分解判据（对应 cheevj 存量
  ``data/verify_result.py``）——四条硬判据同时成立才通过：升序
  ``diff(W) >= -sort_atol``、特征值逐元素 ``|W - golden| <= eigen_atol *
  min(1, max|golden|) + eigen_rtol * |golden|``（绝对容差随 golden 量级缩放）、
  特征向量残差 ``‖A·V - V·diag(W)‖_F / max(‖A‖_F, tiny) <= residual_tol``、
  正交性 ``max|V^H V - I| <= ortho_tol``。后两条仅在声明 ``aux``（特征向量文件，
  即 jobz=V）时判定，jobz=N 时省略；``input`` 按声明的 ``triangle`` 共轭镜像重建
  Hermitian 矩阵。非有限的 W 或参考直接判负；需要 ``input`` 与 ``golden``。

可选 ``diagonal_positive: true`` 要求 Cholesky 因子对角元为正实数。

用例的标量参数（如 ``n``、``uplo``）直接作为用例键声明，供 ``argv`` 模板与操作数
``shape`` 引用。profile 语义：

- ``cli``：每个用例独立生成、执行、比对。操作数形如::

      "A": {"file": "A_gm.bin", "dtype": "complex64", "shape": ["n", "n"]}

- ``cholesky``：复用 ``tests/utils/cholesky/fixtures.py`` 的 manifest 机制，用例字段
  由算子 golden.py 的 ``case_spec`` 映射成公共 CaseSpec；生成一次、执行一次、整表比对
  （残差判据由 fixtures 内建，精度声明作为文档口径校验为 ``residual`` 策略）。
"""

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

from solver_smoke.operands import operand_shape

CASES_DIR = "st"
CASES_FILENAME = "cases.json"
CLI_PROFILE = "cli"
FIXTURE_PROFILE = "cholesky"
PROFILES = (CLI_PROFILE, FIXTURE_PROFILE)
DEFAULT_BINARY = "{op}_test"
DEFAULT_DEADLINE = 180
# 精度策略：逐元素、Cholesky/LU/QR/求逆/特征分解后向判据与主元范围。
STRATEGIES = (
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
# 需要 CPU 参考文件的策略（residual 族只用输入做后向判据，无需 golden；
# eigen_residual 的特征值判据须比对 CPU eigh 参考谱）。
GOLDEN_STRATEGIES = ("relative", "absolute", "eigen_residual")
# 必须显式声明三角区域的策略（因子/Hermitian 重建只覆盖一半矩阵）。
TRIANGLE_STRATEGIES = ("residual", "eigen_residual")
# 必须引用输入矩阵（'input'）的策略：后向判据的参照物。
INPUT_STRATEGIES = (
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
# 必须内联声明辅助操作数（'aux'，如 QR 因子输出附带的 tau 向量）的策略。
AUX_STRATEGIES = ("qr_residual", "q_unitary_residual", "ormqr_backward_residual")
# 必须声明第二份输入（'factors'，Householder 因子矩阵 A）的策略：sormqr 的乘法后向判据
# 需要 A 来重建显式 Q 与逐反射子施加路径（SQRT03），与 C（'input'）分列两份输入。
FACTORS_STRATEGIES = ("ormqr_backward_residual",)
# runner 按名称读取的操作数及其来源。aux 和 unitary_q 是内联声明。
OPERAND_REFERENCES = {
    "input": ("inputs", "needs an existing input name"),
    "pivots": ("outputs", "needs a 'pivots' output"),
    "rhs": ("inputs", "needs an 'rhs' input"),
    "factors": ("inputs", "needs a 'factors' input"),
}
# 用例标量参数（side/trans）由 runner 透传给判据，本表只约束 accuracy 块内的可选标量键。
_CASE_SCALAR_KEYS = ("side", "trans")
# accuracy 块允许的全部键（与 compare.py 的 accuracy.get 消费点一一对应）：未知/拼写
# 错误键（如 rttol）在加载期拒绝，避免静默回落 dtype 默认阈值。
ACCURACY_THRESHOLD_KEYS = (
    "rtol",
    "atol",
    "residual_limit",
    "dqrt01_factor",
    "dqrt01_floor",
    "dqrt01_cap",
    "ulp_factor",
    "hard_limit_floor",
    "ortho_tol",
    "eps",
    "unitary_factor",
    "unitary_floor",
    "multiply_factor",
    "multiply_floor",
    "max_cols",
    "eigen_atol",
    "eigen_rtol",
    "sort_atol",
    "residual_tol",
    "gels_factor",
    "gels_floor",
)
ACCURACY_KEYS = frozenset(ACCURACY_THRESHOLD_KEYS) | frozenset(
    {
        "strategy",
        "mismatch_rate",
        "diagonal_positive",
        "matrix_kind",
        "side",
        "trans",
    }
)
# 可选内联辅助操作数的策略：eigen_residual 在 jobz=N（只求特征值）时不声明特征向量，
# jobz=V 时以 'aux' 引用同输出的特征向量文件做残差与正交性判定。
AUX_OPTIONAL_STRATEGIES = ("eigen_residual",)
# 必须引用主元输出（'pivots'，int32）的策略。
PIVOT_STRATEGIES = ("lu_residual",)
# 架构标签：与根 CMakeLists.txt 的 get_soc_arch_label 保持一致。
ARCHES = ("arch20", "arch22", "arch35")
# 按 dtype 的精度默认值：声明了策略但未给阈值时取这里。
DEFAULT_ACCURACY = {
    "float32": {
        "relative": {"rtol": 2.0**-13, "mismatch_rate": 0.0},
        "absolute": {"atol": 2.0**-13, "mismatch_rate": 0.0},
        "residual": {"residual_limit": 16.0},
        "lu_residual": {"rtol": 2.0**-13, "mismatch_rate": 0.0},
        "pivot": {},
        # 存量 verify_utils 的逆校验口径：isclose(5e-3, 5e-3) + 1e-4 失配占比。
        "inverse_residual": {
            "rtol": 5e-3,
            "atol": 5e-3,
            "mismatch_rate": 1e-4,
        },
        # 批次 6 sgeqrf 存量 SQRT01 口径：max(5*ratio_cpu, 0.1)，无上限封顶；eps=2^-24。
        "qr_residual": {
            "dqrt01_factor": 5.0,
            "dqrt01_floor": 0.1,
            "dqrt01_cap": None,
            "eps": 2.0**-24,
        },
        # 批次 6 sorgqr 存量 SQRT02 口径：max(5*ratio_cpu, 1.5)，分母 m*eps。
        "q_unitary_residual": {
            "unitary_factor": 5.0,
            "unitary_floor": 1.5,
            "eps": 2.0**-24,
        },
        # 批次 6 sormqr 存量 SQRT03 口径：max(5*ratio_cpu, 0.1)，分母 nq*||C||_1*eps。
        "ormqr_backward_residual": {
            "multiply_factor": 5.0,
            "multiply_floor": 0.1,
            "eps": 2.0**-24,
        },
        # cheevj 存量 data/verify_result.py 的四判据口径（Hermitian 特征分解）。
        "eigen_residual": {
            "eigen_atol": 5e-3,
            "eigen_rtol": 5e-3,
            "sort_atol": 1e-5,
            "residual_tol": 1e-2,
            "ortho_tol": 1e-2,
        },
    },
    "complex64": {
        "relative": {"rtol": 2.0**-13, "mismatch_rate": 0.0},
        "absolute": {"atol": 2.0**-13, "mismatch_rate": 0.0},
        "residual": {"residual_limit": 16.0},
        "lu_residual": {"rtol": 2.0**-13, "mismatch_rate": 0.0},
        "pivot": {},
        "inverse_residual": {
            "rtol": 5e-3,
            "atol": 5e-3,
            "mismatch_rate": 1e-4,
        },
        # cgeqrf 存量 data/verify_result.py 的官方现行三判据口径（复数单精度）。
        "qr_residual": {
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
        },
        "eigen_residual": {
            "eigen_atol": 5e-3,
            "eigen_rtol": 5e-3,
            "sort_atol": 1e-5,
            "residual_tol": 1e-2,
            "ortho_tol": 1e-2,
        },
        "q_unitary_residual": {
            "unitary_factor": 5.0,
            "unitary_floor": 1.5,
            "eps": 2.0**-24,
        },
        "ormqr_backward_residual": {
            "multiply_factor": 5.0,
            "multiply_floor": 0.1,
            "eps": 2.0**-24,
        },
        "gels_backward_residual": {"eps": 2.0**-24},
    },
    "float64": {
        "relative": {"rtol": 2.0**-26, "mismatch_rate": 0.0},
        "absolute": {"atol": 2.0**-26, "mismatch_rate": 0.0},
        "residual": {"residual_limit": 16.0},
        "lu_residual": {"rtol": 2.0**-26, "mismatch_rate": 0.0},
        "pivot": {},
        "inverse_residual": {
            "rtol": 5e-3,
            "atol": 5e-3,
            "mismatch_rate": 1e-4,
        },
        # 实数双精度沿用 SQRT01 单门口径（与 float32 同族，eps 取舍入单位 2^-53）。
        "qr_residual": {
            "dqrt01_factor": 5.0,
            "dqrt01_floor": 0.1,
            "dqrt01_cap": None,
            "eps": 2.0**-53,
        },
        "q_unitary_residual": {
            "unitary_factor": 5.0,
            "unitary_floor": 1.5,
            "eps": 2.0**-53,
        },
        "ormqr_backward_residual": {
            "multiply_factor": 5.0,
            "multiply_floor": 0.1,
            "eps": 2.0**-53,
        },
        "eigen_residual": {
            "eigen_atol": 5e-3,
            "eigen_rtol": 5e-3,
            "sort_atol": 1e-5,
            "residual_tol": 1e-2,
            "ortho_tol": 1e-2,
        },
    },
    "int32": {
        "relative": {"rtol": 0.0, "mismatch_rate": 0.0},
        "absolute": {"atol": 0.0, "mismatch_rate": 0.0},
        "pivot": {},
    },
}
# 用例保留字段：不参与 argv 渲染。
META_KEYS = ("name", "description", "smoke", "seed", "argv", "inputs", "outputs")
SUPPORTED_DTYPES = ("complex64", "float32", "float64", "int32")
# argv 只接受标量：禁止空白、路径分隔与 shell 元字符。
_SAFE_TOKEN = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.+-")
# 声明的文件名直接拼进数据目录，限制为普通文件名字符。
_FILE_CHARS = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-")
# eigen_residual 的结构化乘法白名单（与 cheevj st/golden.py 的构造器同名）：
# compare.apply_hermitian 逐条核验结构后才走快速路径，白名单只是声明层把关。
MATRIX_KINDS = frozenset(
    {
        "random_hermitian",
        "diagonal",
        "identity",
        "circulant",
        "sparse_2x2",
        "repeated",
        "clustered",
        "tiny",
        "cross_scale",
    }
)


@dataclass
class Suite:
    """A validated cases.json document."""

    profile: str
    cases: list = field(default_factory=list)
    binary: str = DEFAULT_BINARY
    deadline: int = DEFAULT_DEADLINE
    argv: tuple = ("{device}",)
    requires_arch: tuple = ()
    accuracy: dict = field(default_factory=dict)

    def supports_arch(self, arch_label):
        """True when the architecture gate is absent or names this arch label."""
        if not self.requires_arch:
            return True
        lowered = (arch_label or "").strip().lower()
        return any(str(arch).lower() == lowered for arch in self.requires_arch)


def cases_path(op_dir):
    return Path(op_dir) / CASES_DIR / CASES_FILENAME


def has_declared_cases(op_dir):
    """True when the operator provides a declared smoke suite."""
    return cases_path(op_dir).is_file()


def storage_dtype(name, owner="operand"):
    """Validate and return the declared element type name."""
    if not isinstance(name, str) or name not in SUPPORTED_DTYPES:
        raise ValueError(
            f"{owner}: dtype must be one of {SUPPORTED_DTYPES}, got {name!r}"
        )
    return name


def check_filename(name, owner):
    """Declared file names become paths under the data directory; keep them plain."""
    if not isinstance(name, str) or not name or name.startswith("."):
        raise ValueError(
            f"{owner}: file name {name!r} must be a plain [A-Za-z0-9_.-] token"
        )
    if not set(name) <= _FILE_CHARS:
        raise ValueError(
            f"{owner}: file name {name!r} must be a plain [A-Za-z0-9_.-] token"
        )
    return name


def operand_file(operand, owner="operand"):
    """Resolve the mandatory ``file`` of one operand declaration."""
    return check_filename(operand.get("file"), f"{owner}.file")


def json_signature(case):
    """Exclude identity and smoke selection metadata from the parameter signature."""
    stripped = {
        key: value
        for key, value in case.items()
        if key not in ("name", "description", "smoke")
    }
    return json.dumps(stripped, sort_keys=True, separators=(",", ":"), default=str)


def smoke_cases_of(cases):
    return [case for case in cases if case.get("smoke", True)]


def _validate_arches(document, source, allowed=ARCHES):
    """Case restrictions may narrow the architectures supported by the suite."""
    requires = document.get("requires_arch", [])
    if not isinstance(requires, list) or not all(
        isinstance(token, str) and token in allowed for token in requires
    ):
        raise ValueError(f"{source}: requires_arch must be a list of {allowed}")
    return requires


def _operand_files(operand_name, spec, group):
    files = [(operand_name, spec["file"])]
    if group != "outputs":
        return files
    for auxiliary in ("aux", "unitary_q"):
        aux_spec = spec.get(auxiliary)
        if isinstance(aux_spec, dict) and "file" in aux_spec:
            files.append((f"{operand_name}.{auxiliary}", aux_spec["file"]))
    if isinstance(spec.get("rhs_output"), str):
        files.append((f"{operand_name}.rhs_output", spec["rhs_output"]))
    return files


def _claim_unique_files(files, seen_files, source, name, group):
    for owner_name, file_name in files:
        if file_name in seen_files:
            raise ValueError(
                f"{source}: case {name!r} {group} operands {seen_files[file_name]!r} "
                f"and {owner_name!r} share the file {file_name!r}; "
                "each operand needs a distinct file"
            )
        seen_files[file_name] = owner_name


def _check_operand_files_unique(case, name, source):
    """同组操作数及输出侧辅助文件不得复用同一文件；须在 _validate_operands 之后调用。"""
    for group in ("inputs", "outputs"):
        seen_files = {}
        for operand_name, spec in case[group].items():
            files = _operand_files(operand_name, spec, group)
            _claim_unique_files(files, seen_files, source, name, group)


def _validate_case(case, position, profile, source, suite_accuracy):
    if not isinstance(case, dict):
        raise ValueError(f"{source}: case {position} must be an object")
    name = case.get("name")
    if not isinstance(name, str) or not name:
        raise ValueError(f"{source}: case {position} needs a non-empty name")
    if not isinstance(case.get("smoke", True), bool):
        raise ValueError(f"{source}: case {name!r} smoke must be a boolean")
    argv = case.get("argv")
    if "argv" in case and (
        not isinstance(argv, list) or not all(isinstance(token, str) for token in argv)
    ):
        raise ValueError(f"{source}: case {name!r} argv must be a list of strings")
    if profile == CLI_PROFILE:
        seed = case.get("seed", 0)
        entropy = seed if isinstance(seed, list) else [seed]
        if not entropy or any(type(item) is not int or item < 0 for item in entropy):
            operator = Path(source).parts[-3]
            raise ValueError(
                f"{source}: {operator}/{name} seed must be a non-negative integer "
                "or a non-empty list of non-negative integers"
            )
        _validate_operands(case, name, source, suite_accuracy)
        # 同组重名：inputs 会被生成器后写覆盖、outputs 会让判据把同一次设备写入
        # 当两个操作数各自的输出，都是加载期可静态发现的声明错误。
        _check_operand_files_unique(case, name, source)
        _check_operand_shapes(case, name, source)


def _check_operand_shapes(case, name, source):
    """在用例加载时解析输入和输出维度，避免运行后才发现声明错误。"""
    for group in ("inputs", "outputs"):
        for operand_name, spec in case[group].items():
            owner = f"{source}: case {name!r} {group}.{operand_name}"
            operand_shape({**spec, "name": owner}, case)
    for operand_name, spec in case["outputs"].items():
        for key in ("aux", "unitary_q"):
            inline = spec.get(key)
            if isinstance(inline, dict):
                owner = f"{source}: case {name!r} outputs.{operand_name}.{key}"
                operand_shape({**inline, "name": owner}, case)


def _plain_number(value):
    """True for a real number that is not a bool (JSON booleans are not thresholds)."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


# ``dqrt01_cap`` uses None to mean "no cap"; all other threshold keys must be numeric.
NULLABLE_ACCURACY_THRESHOLD_KEYS = ("dqrt01_cap",)


def _validate_accuracy_thresholds(block, owner, keys):
    for key in keys:
        if key not in block:
            continue
        value = block[key]
        if value is None:
            if key in NULLABLE_ACCURACY_THRESHOLD_KEYS:
                continue
            raise ValueError(
                f"{owner}: accuracy.{key} must be a non-negative number, got None"
            )
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"{owner}: accuracy.{key} must be finite")
        if not _plain_number(value) or value < 0:
            raise ValueError(f"{owner}: accuracy.{key} must be a non-negative number")
        if isinstance(value, int):
            try:
                finite = math.isfinite(float(value))
            except OverflowError:
                finite = False
            if not finite:
                raise ValueError(f"{owner}: accuracy.{key} must be finite")


def _validate_accuracy_block(block, owner):
    """Validate one accuracy declaration (strategy is checked by the resolver)."""
    if not isinstance(block, dict):
        raise ValueError(f"{owner}: accuracy must be an object")
    unknown = sorted(key for key in block if key not in ACCURACY_KEYS)
    if unknown:
        raise ValueError(f"{owner}: unknown accuracy key(s): {', '.join(unknown)}")
    _validate_accuracy_thresholds(block, owner, ACCURACY_THRESHOLD_KEYS)
    max_cols = block.get("max_cols")
    if isinstance(max_cols, float) and not max_cols.is_integer():
        raise ValueError(f"{owner}: accuracy.max_cols must be a whole number")
    if "mismatch_rate" in block:
        rate = block["mismatch_rate"]
        if not _plain_number(rate) or not 0.0 <= rate <= 1.0:
            raise ValueError(f"{owner}: accuracy.mismatch_rate must be within [0, 1]")

    if "diagonal_positive" in block and not isinstance(
        block["diagonal_positive"], bool
    ):
        raise ValueError(f"{owner}: accuracy.diagonal_positive must be a boolean")
    kind = block.get("matrix_kind")
    if kind is not None and not (isinstance(kind, str) and kind in MATRIX_KINDS):
        raise ValueError(
            f"{owner}: accuracy.matrix_kind must be one of {sorted(MATRIX_KINDS)}, "
            f"got {kind!r}"
        )
    for key, allowed in (("side", ("L", "R")), ("trans", ("N", "T", "C"))):
        if key in block and block[key] not in allowed:
            raise ValueError(
                f"{owner}: accuracy.{key} must be one of {allowed}, got {block[key]!r}"
            )
    return block


def resolve_accuracy(suite_accuracy, case_accuracy, operand, dtype, owner):
    """Merge suite/case/operand accuracy layers and fill dtype defaults.

    声明次序（后者覆盖前者）：套件 ``accuracy`` → 用例 ``accuracy`` → 输出操作数
    ``accuracy``；策略必须显式声明，未声明的阈值取 ``DEFAULT_ACCURACY[dtype]``。
    """
    merged = {}
    for layer in (suite_accuracy, case_accuracy, operand.get("accuracy", {})):
        _validate_accuracy_block(layer, owner)
        merged.update(layer)
    strategy = merged.get("strategy")
    if strategy not in STRATEGIES:
        raise ValueError(
            f"{owner}: accuracy.strategy must be one of {STRATEGIES}, got {strategy!r}"
        )
    dtype_defaults = DEFAULT_ACCURACY.get(dtype, {}).get(strategy)
    if dtype_defaults is None:
        raise ValueError(
            f"{owner}: strategy {strategy!r} is unsupported for dtype {dtype!r}"
        )
    resolved = {**dtype_defaults, **merged}
    return resolved


def _validate_error_bounds(spec, owner):
    """Validate the optional elementwise bounds consumed by compare_operand."""
    for key in ("max_mere", "max_mare"):
        if key not in spec:
            continue
        value = spec[key]
        try:
            valid = _plain_number(value) and value >= 0 and math.isfinite(value)
        except OverflowError:
            valid = False
        if not valid:
            raise ValueError(f"{owner}: {key} must be a finite non-negative number")
        if not spec.get("golden"):
            raise ValueError(f"{owner}: {key} needs a golden reference")


def _validate_inline_outputs(spec, owner):
    for key in ("aux", "unitary_q"):
        if spec.get(key) is not None:
            _validate_operand(spec[key], f"{owner}.{key}", key)


def _validate_operands(case, name, source, suite_accuracy):
    inputs, outputs = case.get("inputs"), case.get("outputs")
    if not isinstance(inputs, dict) or not inputs:
        raise ValueError(f"{source}: case {name!r} needs a non-empty inputs section")
    if not isinstance(outputs, dict) or not outputs:
        raise ValueError(f"{source}: case {name!r} needs a non-empty outputs section")
    for group, operands in (("inputs", inputs), ("outputs", outputs)):
        for operand_name, spec in operands.items():
            owner = f"{source}: case {name!r} {group}.{operand_name}"
            _validate_operand(spec, owner, operand_name)
    case_accuracy = case.get("accuracy", {})
    if "accuracy" in case:
        _validate_accuracy_block(case_accuracy, f"{source}: case {name!r}.accuracy")
    golden_dtypes = {}
    golden_counts = {}
    for operand_name, spec in outputs.items():
        owner = f"{source}: case {name!r} outputs.{operand_name}"
        golden = spec.get("golden")
        if golden:
            dtype = golden_dtypes.setdefault(golden, spec["dtype"])
            if dtype != spec["dtype"]:
                raise ValueError(
                    f"{owner}: golden file {golden!r} has conflicting dtypes "
                    f"{dtype} and {spec['dtype']}"
                )
            count = math.prod(operand_shape(spec, case))
            previous = golden_counts.setdefault(golden, count)
            if previous != count:
                raise ValueError(
                    f"{owner}: golden file {golden!r} has conflicting element counts "
                    f"{previous} and {count}"
                )
        for key, (group, requirement) in OPERAND_REFERENCES.items():
            if key not in spec:
                continue
            ref = spec[key]
            if not isinstance(ref, str) or not ref or ref not in case[group]:
                raise ValueError(
                    f"{owner}.{key} must be an operand name in {group} "
                    f"({requirement}), got {ref!r}"
                )
        _validate_inline_outputs(spec, owner)
        _validate_error_bounds(spec, owner)
        strategy = resolve_accuracy(
            suite_accuracy, case_accuracy, spec, spec.get("dtype"), owner
        )["strategy"]
        if strategy in GOLDEN_STRATEGIES and not spec.get("golden"):
            raise ValueError(f"{owner}: strategy {strategy} needs a golden file")
        if strategy in INPUT_STRATEGIES and spec.get("input") not in inputs:
            raise ValueError(
                f"{owner}: {strategy} strategy needs an existing input name"
            )
        if strategy in PIVOT_STRATEGIES:
            pivot_name = spec.get("pivots")
            pivot_spec = outputs.get(pivot_name) if pivot_name else None
            if pivot_spec is None or pivot_spec.get("dtype") != "int32":
                raise ValueError(
                    f"{owner}: {strategy} strategy needs a 'pivots' output "
                    "referencing an int32 operand"
                )
        if strategy in AUX_STRATEGIES or strategy in AUX_OPTIONAL_STRATEGIES:
            aux = spec.get("aux")
            jobz = None
            if strategy in AUX_OPTIONAL_STRATEGIES:
                raw_jobz = case.get("jobz", "V")
                if not isinstance(raw_jobz, str) or raw_jobz.upper() not in ("N", "V"):
                    raise ValueError(
                        f"{source}: case {name!r} jobz must be 'N' or 'V', got "
                        f"{raw_jobz!r}"
                    )
                jobz = raw_jobz.upper()
            if aux is None:
                if strategy in AUX_STRATEGIES:
                    raise ValueError(
                        f"{owner}: {strategy} strategy needs an inline 'aux' operand "
                        "(file/dtype/shape) such as the QR tau vector"
                    )
                # eigen_residual 在 jobz=N 时不声明 aux：算子不写特征向量，残差与
                # 正交性判据不适用，只剩升序与特征值两条判据；jobz=V 却缺少 aux 时
                # 会把四个判据静默降级成仅特征值判据，必须在加载期拒绝。
                if jobz == "V":
                    raise ValueError(
                        f"{owner}: strategy {strategy} with jobz='V' needs an inline "
                        "'aux' operand for the eigenvector residual/orthogonality gates"
                    )
        if strategy == "gels_backward_residual":
            rhs = spec.get("rhs")
            rhs_spec = inputs.get(rhs) if rhs else None
            if rhs_spec is None:
                raise ValueError(f"{owner}: {strategy} needs an 'rhs' input reference")
            rhs_output = spec.get("rhs_output")
            if rhs_output is None:
                raise ValueError(
                    f"{owner}: {strategy} needs an explicit 'rhs_output' file"
                )
            check_filename(rhs_output, f"{owner}.rhs_output")
            if rhs_output == spec["file"]:
                raise ValueError(f"{owner}: rhs_output must differ from the X output")
            if rhs_spec.get("dtype") != spec.get("dtype"):
                raise ValueError(f"{owner}: rhs must use the tested dtype")
            if inputs[spec["input"]].get("dtype") != spec.get("dtype"):
                raise ValueError(
                    f"{owner}: coefficient input must use the tested dtype"
                )
        if strategy in FACTORS_STRATEGIES:
            if spec.get("factors") not in inputs:
                raise ValueError(
                    f"{owner}: {strategy} strategy needs a 'factors' input "
                    "(the Householder factor matrix A produced by geqrf)"
                )
            # 设备显式 Q 与 tau 一样是「辅助操作数」：只作为 SQRT03 的 op2 参考，
            # 不参与独立判定（legacy sormqr 未对 Q 加正交性门，迁移不得新增判据）。
            unitary = spec.get("unitary_q")
            if not isinstance(unitary, dict):
                raise ValueError(
                    f"{owner}: {strategy} needs an inline 'unitary_q' operand "
                    "(file/dtype/shape) with the device sorgqr explicit Q"
                )
            if unitary["file"] == spec["file"]:
                raise ValueError(
                    f"{owner}: unitary_q and the tested output need distinct files"
                )
            if unitary.get("dtype") != spec.get("dtype"):
                raise ValueError(
                    f"{owner}: unitary_q must use the tested output dtype "
                    f"({spec.get('dtype')!r})"
                )
        # sormqr 的 op(Q) 方向由用例标量 side/trans 声明，runner 透传给判据。
        for scalar_key in _CASE_SCALAR_KEYS:
            if scalar_key not in case:
                continue
            allowed = ("L", "R") if scalar_key == "side" else ("N", "T", "C")
            if case[scalar_key] not in allowed:
                raise ValueError(
                    f"{source}: case {name!r} {scalar_key} must be one of {allowed}"
                )
        if spec.get("triangle") not in ("lower", "upper"):
            if strategy in TRIANGLE_STRATEGIES:
                raise ValueError(
                    f"{owner}: strategy {strategy} needs triangle 'lower' or 'upper'"
                )
            if "triangle" in spec:
                raise ValueError(f"{owner}: triangle must be 'lower' or 'upper'")


def _validate_operand(spec, owner, operand_name):
    if not isinstance(spec, dict):
        raise ValueError(f"{owner} must be an object")
    storage_dtype(spec.get("dtype"), owner)
    operand_file(spec, owner)
    shape = spec.get("shape")
    # 1 元 = 向量（如 cheevj 的特征值 W），2 元 = 单矩阵，
    # 3 元 = 批量 (batch, rows, columns)：求逆族批量算子需要。
    if not isinstance(shape, (list, tuple)) or len(shape) not in (1, 2, 3):
        raise ValueError(
            f"{owner}: shape must be [count], [rows, columns] or "
            f"[batch, rows, columns], got {shape!r}"
        )
    if spec.get("golden"):
        check_filename(spec["golden"], f"{owner}.golden")


def _validate_unique(cases, source):
    seen = set()
    for case in cases:
        name = case["name"]
        if name in seen:
            raise ValueError(f"{source}: duplicate case name {name!r}")
        seen.add(name)
    signatures = {}
    for case in smoke_cases_of(cases):
        signature = json_signature(case)
        if signature in signatures:
            raise ValueError(
                f"{source}: cases {signatures[signature]!r} and {case['name']!r} declare identical parameters"
            )
        signatures[signature] = case["name"]


def _unique_fields(pairs, source):
    fields = {}
    for key, value in pairs:
        if key in fields:
            raise ValueError(f"{source}: duplicate JSON field {key!r}")
        fields[key] = value
    return fields


def _validate_binary_template(template, source):
    """Validate the executable template so it stays a plain file name in tests/<op>."""
    if not isinstance(template, str) or not template:
        raise ValueError(f"{source}: binary must be a non-empty string")
    rendered = template.replace("{op}", "op")
    has_placeholder = "{" in rendered or "}" in rendered
    has_bad_path = ".." in rendered or not set(rendered) <= _FILE_CHARS
    if has_placeholder or has_bad_path:
        raise ValueError(
            f"{source}: binary template {template!r} is invalid; it must format to a "
            "plain file name with only [A-Za-z0-9_.-] characters"
        )
    return template


def load(op_dir):
    """Return the validated :class:`Suite` declared under an operator test directory."""
    path = cases_path(op_dir)
    source = f"tests/{Path(op_dir).name}/{CASES_DIR}/{CASES_FILENAME}"
    document = json.loads(
        path.read_text(encoding="utf-8"),
        object_pairs_hook=lambda pairs: _unique_fields(pairs, source),
    )
    if not isinstance(document, dict):
        raise ValueError(f"{source}: top level must be an object")
    profile = document.get("profile")
    if profile not in PROFILES:
        raise ValueError(
            f"{source}: profile must be one of {PROFILES}, got {profile!r}"
        )
    deadline = document.get("deadline", DEFAULT_DEADLINE)
    if isinstance(deadline, bool) or not isinstance(deadline, int) or deadline < 1:
        raise ValueError(f"{source}: deadline must be a positive integer")
    argv = document.get("argv", ["{device}"])
    if not isinstance(argv, list) or not all(isinstance(token, str) for token in argv):
        raise ValueError(f"{source}: argv must be a list of strings")
    binary = _validate_binary_template(document.get("binary", DEFAULT_BINARY), source)
    accuracy = document.get("accuracy", {})
    _validate_accuracy_block(accuracy, f"{source}: accuracy")
    cases = document.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError(f"{source}: cases must be a non-empty list")
    requires = _validate_arches(document, source)
    for position, case in enumerate(cases):
        _validate_case(case, position, profile, source, accuracy)
        owner = f"{source}: case {case['name']!r}"
        _validate_arches(case, owner, requires or ARCHES)
    _validate_unique(cases, source)
    return Suite(
        profile=profile,
        cases=cases,
        binary=binary,
        deadline=deadline,
        argv=tuple(argv),
        requires_arch=tuple(requires),
        accuracy=dict(accuracy),
    )


def smoke_cases(suite):
    """Declared cases that participate in the CI smoke run."""
    return smoke_cases_of(suite.cases)


def safe_token(value):
    """Reject values that could smuggle whitespace or shell metacharacters into argv."""
    return bool(value) and set(value) <= _SAFE_TOKEN
