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

三种策略：

- ``relative``：逐元素 ``|actual - golden| <= rtol * max|golden|``，允许
  ``mismatch_rate`` 比例失配；需要 ``golden`` 参考文件与 ``triangle``。
- ``absolute``：逐元素 ``|actual - golden| <= atol``（同样支持
  ``mismatch_rate``/``triangle``）；需要 ``golden`` 参考文件。
- ``residual``：后向残差判据——用设备因子在声明三角上重建并与原矩阵比较，按
  ``n * ||A|| * eps`` 归一化后须 ``<= residual_limit``；需要 ``input`` 操作数名。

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
from dataclasses import dataclass, field
from pathlib import Path

CASES_DIR = "st"
CASES_FILENAME = "cases.json"
CLI_PROFILE = "cli"
FIXTURE_PROFILE = "cholesky"
PROFILES = (CLI_PROFILE, FIXTURE_PROFILE)
DEFAULT_BINARY = "{op}_test"
DEFAULT_DEADLINE = 180
# 三种精度策略：相对误差 / 绝对误差 / 残差比对。
STRATEGIES = ("relative", "absolute", "residual")
# 需要 CPU 参考文件的策略（residual 只用输入做后向残差，无需 golden）。
GOLDEN_STRATEGIES = ("relative", "absolute")
# 必须显式声明三角区域的策略（Cholesky 因子重建只覆盖一半矩阵）。
TRIANGLE_STRATEGIES = ("residual",)
# 架构标签：与根 CMakeLists.txt 的 get_soc_arch_label 保持一致。
ARCHES = ("arch20", "arch22", "arch35")
# 按 dtype 的精度默认值：声明了策略但未给阈值时取这里。
DEFAULT_ACCURACY = {
    "float32": {
        "relative": {"rtol": 2.0**-13, "mismatch_rate": 0.0},
        "absolute": {"atol": 2.0**-13, "mismatch_rate": 0.0},
        "residual": {"residual_limit": 16.0},
    },
    "complex64": {
        "relative": {"rtol": 2.0**-13, "mismatch_rate": 0.0},
        "absolute": {"atol": 2.0**-13, "mismatch_rate": 0.0},
        "residual": {"residual_limit": 16.0},
    },
    "float64": {
        "relative": {"rtol": 2.0**-26, "mismatch_rate": 0.0},
        "absolute": {"atol": 2.0**-26, "mismatch_rate": 0.0},
        "residual": {"residual_limit": 16.0},
    },
    "int32": {
        "relative": {"rtol": 0.0, "mismatch_rate": 0.0},
        "absolute": {"atol": 0.0, "mismatch_rate": 0.0},
    },
}
# 用例保留字段：不参与 argv 渲染。
META_KEYS = ("name", "description", "smoke", "seed", "argv", "inputs", "outputs")
SUPPORTED_DTYPES = ("complex64", "float32", "float64", "int32")
# argv 只接受标量：禁止空白、路径分隔与 shell 元字符。
_SAFE_TOKEN = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.+-")
# 声明的文件名直接拼进数据目录，限制为普通文件名字符。
_FILE_CHARS = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-")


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
    """Stable parameter signature; identity fields (name/description) excluded."""
    stripped = {
        key: value for key, value in case.items() if key not in ("name", "description")
    }
    return json.dumps(stripped, sort_keys=True, separators=(",", ":"), default=str)


def smoke_cases_of(cases):
    return [case for case in cases if case.get("smoke", True)]


def _validate_case(case, position, profile, source, suite_accuracy):
    if not isinstance(case, dict):
        raise ValueError(f"{source}: case {position} must be an object")
    name = case.get("name")
    if not isinstance(name, str) or not name:
        raise ValueError(f"{source}: case {position} needs a non-empty name")
    if not isinstance(case.get("smoke", True), bool):
        raise ValueError(f"{source}: case {name!r} smoke must be a boolean")
    argv = case.get("argv")
    if argv is not None and (
        not isinstance(argv, list) or not all(isinstance(token, str) for token in argv)
    ):
        raise ValueError(f"{source}: case {name!r} argv must be a list of strings")
    if profile == CLI_PROFILE:
        _validate_operands(case, name, source, suite_accuracy)


def _plain_number(value):
    """True for a real number that is not a bool (JSON booleans are not thresholds)."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _validate_accuracy_block(block, owner):
    """Validate one accuracy declaration (strategy is checked by the resolver)."""
    if not isinstance(block, dict):
        raise ValueError(f"{owner}: accuracy must be an object")
    for key in ("rtol", "atol", "residual_limit"):
        value = block.get(key)
        if value is None:
            continue
        if not _plain_number(value) or value < 0:
            raise ValueError(f"{owner}: accuracy.{key} must be a non-negative number")
    rate = block.get("mismatch_rate")
    if rate is None:
        pass
    elif not _plain_number(rate) or not 0.0 <= rate <= 1.0:
        raise ValueError(f"{owner}: accuracy.mismatch_rate must be within [0, 1]")
    if "diagonal_positive" in block and not isinstance(
        block["diagonal_positive"], bool
    ):
        raise ValueError(f"{owner}: accuracy.diagonal_positive must be a boolean")
    return block


def resolve_accuracy(suite_accuracy, case_accuracy, operand, dtype, owner):
    """Merge suite/case/operand accuracy layers and fill dtype defaults.

    声明次序（后者覆盖前者）：套件 ``accuracy`` → 用例 ``accuracy`` → 输出操作数
    ``accuracy``；策略必须显式声明，未声明的阈值取 ``DEFAULT_ACCURACY[dtype]``。
    """
    merged = {}
    for layer in (suite_accuracy, case_accuracy, operand.get("accuracy") or {}):
        if layer:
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
    case_accuracy = case.get("accuracy") or {}
    if case_accuracy:
        _validate_accuracy_block(case_accuracy, f"{source}: case {name!r}.accuracy")
    for operand_name, spec in outputs.items():
        owner = f"{source}: case {name!r} outputs.{operand_name}"
        strategy = resolve_accuracy(
            suite_accuracy, case_accuracy, spec, spec.get("dtype"), owner
        )["strategy"]
        if strategy in GOLDEN_STRATEGIES and not spec.get("golden"):
            raise ValueError(f"{owner}: strategy {strategy} needs a golden file")
        if strategy == "residual" and spec.get("input") not in inputs:
            raise ValueError(f"{owner}: residual strategy needs an existing input name")
        if strategy in TRIANGLE_STRATEGIES and spec.get("triangle") not in (
            "lower",
            "upper",
        ):
            raise ValueError(
                f"{owner}: strategy {strategy} needs triangle 'lower' or 'upper'"
            )


def _validate_operand(spec, owner, operand_name):
    if not isinstance(spec, dict):
        raise ValueError(f"{owner} must be an object")
    storage_dtype(spec.get("dtype"), owner)
    operand_file(spec, owner)
    shape = spec.get("shape")
    if not isinstance(shape, (list, tuple)) or len(shape) != 2:
        raise ValueError(f"{owner}: shape must be [rows, columns], got {shape!r}")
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


def load(op_dir):
    """Return the validated :class:`Suite` declared under an operator test directory."""
    path = cases_path(op_dir)
    document = json.loads(path.read_text(encoding="utf-8"))
    source = f"tests/{Path(op_dir).name}/{CASES_DIR}/{CASES_FILENAME}"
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
    accuracy = document.get("accuracy", {})
    _validate_accuracy_block(accuracy, f"{source}: accuracy")
    cases = document.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError(f"{source}: cases must be a non-empty list")
    for position, case in enumerate(cases):
        _validate_case(case, position, profile, source, accuracy)
    _validate_unique(cases, source)
    requires = document.get("requires_arch", [])
    if not isinstance(requires, list) or not all(
        isinstance(token, str) and token in ARCHES for token in requires
    ):
        raise ValueError(f"{source}: requires_arch must be a list of {ARCHES}")
    return Suite(
        profile=profile,
        cases=cases,
        binary=str(document.get("binary", DEFAULT_BINARY)),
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
