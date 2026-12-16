# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Keep the MIX-family split-K cap in sync between kernel and its four hosts."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

SRC = ROOT / "src"

KERNEL_CAP = SRC / "sgeqrf" / "kernel" / "mix_common.hpp"
HOST_CAPS = {
    SRC / "sgels" / "arch35" / "sgels_host.cpp": "GELS_KSPLIT_MAX",
    SRC / "sorgqr" / "arch35" / "sorgqr_host.cpp": "ORGQR_KSPLIT_MAX",
    SRC / "sormqr" / "arch35" / "sormqr_host.cpp": "ORMQR_KSPLIT_MAX",
    SRC / "xlarft" / "arch35" / "xlarft_host.cpp": "XLARFT_KSPLIT_MAX",
}

# Five ops share mix_common.hpp split-K path; KSPLIT_MAX has five definition
# sites (one kernel + four hosts). The contract "host >= kernel" is comment-only;
# this test makes drift CI-visible: new 6th site, lost definition, or host < kernel
# all turn red. Extra headroom on host side is allowed ( costs workspace only).
_CAP_RE = re.compile(r"constexpr\s+\w+\s+(\w*KSPLIT_MAX)\s*=\s*(\d+)")

_SOURCE_SUFFIXES = (".h", ".hpp", ".cpp", ".cc", ".inc")


def _collect_definitions():
    """Scan every C/C++ source under src/ for K-split cap definitions."""
    found = {}
    for path in sorted(SRC.rglob("*")):
        if path.suffix not in _SOURCE_SUFFIXES:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for match in _CAP_RE.finditer(text):
            entries = found.setdefault(path.relative_to(ROOT).as_posix(), [])
            entries.append((match.group(1), int(match.group(2))))
    return found


def _expected_sites():
    """Build the mapping of expected definition paths to symbols."""
    expected = {KERNEL_CAP.relative_to(ROOT).as_posix(): "KSPLIT_MAX"}
    for path, symbol in HOST_CAPS.items():
        expected[path.relative_to(ROOT).as_posix()] = symbol
    return expected


def test_host_mix_ksplit_definition_sites_are_exactly_five():
    """Exactly one kernel-side and one host-side cap definition must exist."""
    found = _collect_definitions()
    expected = _expected_sites()
    unexpected = sorted(set(found) - set(expected))
    missing = sorted(set(expected) - set(found))
    assert not missing, "K-split cap definition disappeared from: " + ", ".join(missing)
    assert not unexpected, (
        "New K-split cap definition site (sync it here): " + ", ".join(unexpected)
    )
    for path, entries in found.items():
        want_symbol = expected.get(path, "")
        for name, value in entries:
            assert name == want_symbol, f"unexpected symbol {name} in {path}"
            assert value > 0, f"non-positive cap {name}={value} in {path}"


def test_host_mix_ksplit_caps_cover_the_kernel_cap():
    """Every host cap must be >= the kernel cap, per the in-tree contract."""
    found = _collect_definitions()
    kernel_path = KERNEL_CAP.relative_to(ROOT).as_posix()
    assert kernel_path in found, "kernel cap definition not found"
    kernel_entries = found[kernel_path]
    assert len(kernel_entries) == 1, "kernel cap must be defined exactly once"
    kernel_value = kernel_entries[0][1]
    for path, symbol in HOST_CAPS.items():
        rel = path.relative_to(ROOT).as_posix()
        assert rel in found, f"cap definition missing for {rel}"
        entries = found[rel]
        values = []
        for name, value in entries:
            if name == symbol:
                values.append(value)
        assert len(values) == 1, f"{symbol} must be defined exactly once in {path}"
        assert values[0] >= kernel_value, (
            f"{path.name}:{symbol}={values[0]} must be >= KSPLIT_MAX={kernel_value} "
            "(wsP capacity would silently clamp the kernel's split count)"
        )
