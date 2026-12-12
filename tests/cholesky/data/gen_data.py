# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Generate data for the solver build.sh three-stage sample."""

import argparse
import logging
import shutil
import sys
from pathlib import Path

import numpy as np


def _build_known_output_files():
    prefixes = ("lower", "upper")
    suffixes = (
        "factor",
        "solve",
        "inverse",
        "batch-factor-0",
        "batch-factor-1",
        "batch-solve-0",
        "batch-solve-1",
    )
    names = set()
    for prefix in prefixes:
        for suffix in suffixes:
            names.add(f"{prefix}-{suffix}.bin")
    return frozenset(names)


KNOWN_OUTPUT_FILES = _build_known_output_files()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Generate input matrices for the cholesky build.sh sample.",
    )
    parser.add_argument(
        "--clean-output",
        action="store_true",
        help="Remove output/ even if unexpected non-test files are present.",
    )
    return parser.parse_args(argv)


def prepare_output_dir(output: Path, clean_output: bool):
    if not output.exists():
        output.mkdir(parents=True, exist_ok=True)
        return
    if not clean_output:
        unexpected = [
            entry.name
            for entry in output.iterdir()
            if entry.is_dir() or entry.name not in KNOWN_OUTPUT_FILES
        ]
        if unexpected:
            entries = sorted(unexpected)
            raise RuntimeError(
                f"Refusing to remove unexpected entries in {output}: {entries}. "
                "Re-run with --clean-output to force removal."
            )
    shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)


def main(argv=None):
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    root = Path(__file__).resolve().parent
    output = root / "output"
    input_dir = root / "input"
    prepare_output_dir(output, args.clean_output)
    if input_dir.exists() and any(input_dir.iterdir()):
        logging.info("Overwriting existing input data in %s", input_dir)
    input_dir.mkdir(exist_ok=True)
    n, ld = 17, 20
    a = np.full((n, ld), -12345.125, dtype=np.float32)
    a[:, :n] = np.eye(n, dtype=np.float32) * 3 + np.float32(0.1)
    b = np.full(ld, -12345.125, dtype=np.float32)
    b[:n] = 1
    a.tofile(input_dir / "a.bin")
    b.tofile(input_dir / "b.bin")
    logging.info(
        "Generated n=17, lda=20; LOWER/UPPER; five C APIs and physical batch slots"
    )


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as exc:
        err_logger = logging.getLogger("cholesky_gen_data_err")
        if not err_logger.handlers:
            err_logger.addHandler(logging.StreamHandler(sys.stderr))
        err_logger.propagate = False
        err_logger.error("Error: %s", exc)
        sys.exit(1)
