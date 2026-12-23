# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Common case generation for declared smoke suites.

数据目录固定为 ``tests/<op>/assets/data``：测试二进制按仓库根相对路径读写，
声明式算子（st/cases.json + st/golden.py）全部使用该约定。两个 profile 共用本模块，
文件名一律来自用例声明（见 cases.py 的 ``operand_file``）：

- ``cli``：调用算子 ``st/golden.py`` 的 ``gen_inputs`` / ``golden``，把输入写到
  ``assets/data/input/<file>``、CPU 参考写到 ``assets/data/golden/<golden>``。
- ``cholesky``：把声明用例映射为公共 CaseSpec（``golden.case_spec``），交给
  ``tests/utils/cholesky/fixtures.py`` 的 ``generate(root, op, subset=...)``，生成
  ``manifest.tsv`` + ``input/<index>-*.bin`` + ``golden/<index>.npz``。
"""

import importlib.util
import logging
import shutil
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from solver_smoke import cases as case_decl
from solver_smoke import operands

# 声明的 dtype 名到 numpy 类型的映射（顺序与 cases.SUPPORTED_DTYPES 一致）。
DTYPE_BY_NAME = {
    "complex64": np.complex64,
    "float32": np.float32,
    "float64": np.float64,
    "int32": np.int32,
}


def load_golden(op_dir):
    """Import ``golden.py`` from the operator's ``st/`` declaration directory."""
    path = Path(op_dir) / "st" / "golden.py"
    if not path.is_file():
        raise FileNotFoundError(f"missing golden script: {path}")
    module_name = f"solver_smoke_golden_{Path(op_dir).name}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def numpy_dtype(name, owner="operand"):
    """Resolve a validated declaration dtype into a numpy type."""
    return DTYPE_BY_NAME[case_decl.storage_dtype(name, owner)]


def clear_output(data_dir):
    """Drop stale device outputs so a crashed run cannot be compared against old data."""
    stale = Path(data_dir) / "output"
    shutil.rmtree(stale, ignore_errors=True)
    stale.mkdir(parents=True, exist_ok=True)


def _storage_array(array, dtype_name, owner):
    dtype = numpy_dtype(dtype_name, owner)
    if np.iscomplexobj(array) and not np.issubdtype(dtype, np.complexfloating):
        if np.any(np.imag(array)):
            raise ValueError(
                f"{owner}: imaginary part cannot be stored as {dtype_name}"
            )
        array = np.real(array)
    if dtype == np.int32:
        values = np.asarray(array)
        limits = np.iinfo(dtype)
        if not np.all((values >= limits.min) & (values < int(limits.max) + 1)):
            raise ValueError(f"{owner}: value outside int32 range")
        if np.issubdtype(values.dtype, np.floating) and np.any(
            values != np.trunc(values)
        ):
            raise ValueError(f"{owner}: fractional value cannot be stored as int32")
    try:
        with np.errstate(over="raise"):
            return np.asarray(array, dtype=dtype)
    except (FloatingPointError, OverflowError) as error:
        raise ValueError(f"{owner}: overflow converting to {dtype_name}") from error


def write_matrix(path, array, dtype_name, owner="operand"):
    """Cast to the declared storage dtype and write a raw row-major binary file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.ascontiguousarray(_storage_array(array, dtype_name, owner)).tofile(path)
    return path


def _check_shape(array, spec, case, owner):
    expected = operands.operand_shape({**spec, "name": owner}, case)
    actual = np.shape(array)
    if actual != expected:
        raise ValueError(f"{owner}: generated shape {actual}, expected {expected}")


def generate_cli_case(op, golden, case, data_dir):
    """Write the declared inputs and golden references for one CLI-profile case."""
    owner = f"{op}/{case['name']}"
    try:
        rng = np.random.default_rng(case.get("seed", 0))
    except (TypeError, ValueError) as error:
        raise ValueError(f"{owner}: invalid seed: {error}") from error
    arrays = dict(golden.gen_inputs(case, rng))
    for name, operand in case["inputs"].items():
        if name not in arrays:
            raise ValueError(f"{owner}: golden.gen_inputs omitted input {name!r}")
        # Reference calculations must start from the values the binary reads.
        arrays[name] = _storage_array(arrays[name], operand["dtype"], f"{owner}.{name}")
        file = case_decl.operand_file(operand, f"{owner}.inputs.{name}")
        _check_shape(arrays[name], operand, case, f"{owner}.inputs.{name}")
        write_matrix(
            Path(data_dir) / "input" / file,
            arrays[name],
            operand["dtype"],
            f"{owner}.{name}",
        )
    references = golden.golden(case, arrays)
    # A single row-major file may back several equal-size output views.
    views = {}
    for name, operand in case["outputs"].items():
        declared = operand.get("golden")
        if declared:
            views.setdefault(declared, []).append((name, operand))
    for declared, outputs in views.items():
        if declared not in references:
            raise ValueError(f"{owner}: golden.golden omitted reference {declared!r}")
        name, operand = outputs[0]
        shape = np.shape(references[declared])
        if not any(operands.operand_shape(spec, case) == shape for _, spec in outputs):
            _check_shape(references[declared], operand, case, f"{owner}.outputs.{name}")
        write_matrix(
            Path(data_dir)
            / "golden"
            / case_decl.check_filename(declared, f"{owner}.{name}.golden"),
            references[declared],
            operand["dtype"],
            f"{owner}.{name}",
        )
    write_binding = getattr(golden, "write_golden_binding", None)
    if write_binding is not None:
        write_binding(Path(data_dir), arrays, references)
    logging.info("%s: generated declared case", owner)
    return {"name": case["name"], "profile": case_decl.CLI_PROFILE}


def fixture_specs(golden, selected):
    """Map declared cases onto public CaseSpec values with stable zero-based indices."""
    return [
        replace(golden.case_spec(case), index=index, seed_index=case.get("_seed_index"))
        for index, case in enumerate(selected)
    ]


def generate_fixture_suite(op, golden, selected, data_dir, fixtures):
    """Generate the declared manifest subset; returns ``{case name: index}``."""
    specs = fixture_specs(golden, selected)
    fixtures.generate(Path(data_dir), op=getattr(golden, "OP", op), subset=specs)
    logging.info("%s: generated %d declared fixture cases", op, len(specs))
    return {case["name"]: spec.index for case, spec in zip(selected, specs)}
