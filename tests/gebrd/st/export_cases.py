# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Freeze actual pytest node IDs and verify the declared L1 pair domains offline."""

import argparse
import logging
import csv
from bisect import bisect_right
from collections import Counter, defaultdict
from itertools import combinations, product
from pathlib import Path

import numpy as np
import pytest
import yaml

# These domains come from the test design, independent of collected samples.
REDUCTION = dict(
    group=range(8),
    full_q=(0, 1),
    full_p=(0, 1),
    pad=range(4),
    kind=("random", "diag", "small", "huge"),
)
BATCH = dict(
    group=range(8),
    job=(0, 1),
    truncated=(0, 1),
    pad=(0, 1),
    kind=("random", "diag"),
    want_norm=(False, True),
    gap=(0, 1),
    count=(1, 2, 3, 4, 16, 32),
)


def pairs(row):
    return set(combinations(row.items(), 2))


def coverage(rows, batch):
    domain = BATCH if batch else REDUCTION
    feasible = set()
    for values in product(*domain.values()):
        config = dict(zip(domain, values))
        if batch and config["group"] == 3 and config["truncated"]:
            continue  # n=1 admits only rank 1
        feasible.update(pairs(config))
    seen = set()
    shapes = Counter()
    for row in rows:
        if "group" not in row:
            continue
        seen.update(pairs({key: row[key] for key in domain}))
        shapes[row["m"], row["n"]] += 1
    if seen != feasible:
        raise ValueError(f"Missing {feasible - seen}, unexpected {seen - feasible}")
    return dict(
        domains={k: list(v) for k, v in domain.items()},
        feasible_pairs=len(feasible),
        covered_pairs=len(seen),
        distinct_shapes=len(shapes),
        max_shape_repeats=max(shapes.values()),
    )


def add_dimensions(args, dtype, level, case_id):
    m, n = args["m"], args["n"]
    ld = m + args["pad"]
    args["input_bytes"] = (
        np.dtype(dtype).itemsize
        * (ld * n + 3 * args.get("gap", 0))
        * args.get("count", 1)
    )
    if level == "L1":
        args["group"] = int(case_id.split("_")[1]) // 64
        if "rank" in args:
            args["truncated"] = int(args["rank"] < n)


def coverage_report(op, level, rows):
    sizes = [r["input_bytes"] for r in rows if "input_bytes" in r]
    bins = Counter(
        bisect_right([100 << 20, 500 << 20, 1 << 30], size) for size in sizes
    )
    labels = ["[0,100)", "[100,500)", "[500,1024)", "[1024,+inf)"]
    report = dict(
        cases=len(rows),
        max_input_bytes=max(sizes, default=None),
        input_bytes_scope="numeric source A including column padding and inter-batch gaps",
        capacity_bins_MiB=dict(zip(labels, [bins[i] for i in range(len(labels))])),
        numpy=np.__version__,
        pytest=pytest.__version__,
        seed="default_rng([199,m,n,batch_index])",
    )
    if level == "L1":
        report.update(coverage(rows, "gesvda" in op))
    if level == "L0":
        report["input_kinds"] = sorted({r["kind"] for r in rows if "kind" in r})
        required = {
            "zero",
            "deficient",
            "tiny",
            "negative",
            "ordered",
            "repeated",
            "random",
            "small",
            "huge",
        }
        missing = required - set(report["input_kinds"])
        report["empty"] = sum("test_empty" in r["nodeid"] for r in rows)
        if missing or not report["empty"]:
            raise ValueError(
                f"{op} lacks L0 coverage: {missing}, empty={report['empty']}"
            )
        report["required_input_kinds"] = sorted(required)
    return report


class Inventory:
    def __init__(self):
        self.tables = defaultdict(list)

    def pytest_collection_finish(self, session):
        for item in session.items:
            case = item.callspec
            args = case.params.copy()
            if "layout" in args:
                args["want_norm"], args["gap"], args["count"], *workspace = args.pop("layout")
                if workspace:
                    args["workspace"] = workspace[0]
            dtype = args.pop("dtype", None)
            complex_input = dtype == np.complex64 or args.get("prefix") == "C"
            reduce, generate, svd = (
                ("cgebrd", "cungbr", "cgesvda_strided_batched")
                if complex_input
                else ("sgebrd", "sorgbr", "sgesvda_strided_batched")
            )
            group = args.get("op")
            if item.originalname == "test_reduce":
                ops = [reduce, generate]
            elif item.originalname == "test_l0_no_reflectors" or group == "generate":
                ops = [generate]
            elif group == "gebrd":
                ops = [reduce]
            else:
                ops = [svd]
            level = next(
                x for x in ("L0", "L1", "L2", "large") if x.lower() in item.name.lower()
            )
            if dtype is not None:
                add_dimensions(args, dtype, level, case.id)
            args["dtype"] = "complex64" if complex_input else "float32"
            for op in ops:
                self.tables[op, level].append(dict(nodeid=item.nodeid, **args))

    def write(self, root):
        for (op, level), rows in sorted(self.tables.items()):
            directory = root / op
            directory.mkdir(parents=True, exist_ok=True)
            fields = list(dict.fromkeys(key for row in rows for key in row))
            with (directory / f"{op}_{level}_test_cases.csv").open(
                "w", newline=""
            ) as output:
                writer = csv.DictWriter(output, fieldnames=fields, lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
            report = coverage_report(op, level, rows)
            (directory / f"{op}_{level}_coverage_report.yaml").write_text(
                yaml.safe_dump(report, sort_keys=False)
            )
            logging.info(
                "%s %s %d %s", op, level, len(rows), report.get("covered_pairs", "")
            )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    inventory = Inventory()
    destination = parser.parse_args().output
    suite = Path(__file__).with_name("check_gebrd.py")
    result = pytest.main(["--collect-only", "-qq", str(suite)], plugins=[inventory])
    if result:
        raise SystemExit(result)
    inventory.write(destination)
