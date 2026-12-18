# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host-side coverage for native resource ownership during runner setup."""

import importlib.util
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest


@pytest.fixture
def runner(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root))
    monkeypatch.setitem(sys.modules, "torch", MagicMock())
    spec = importlib.util.spec_from_file_location("cholesky_runner", root / "runner.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def create_native(ref):
    ref.contents.value = 123
    return 0


@pytest.mark.parametrize("stream_created", [False, True])
def test_solver_releases_resources_when_setup_fails(
    runner, monkeypatch, stream_created
):
    acl = MagicMock()
    lib = MagicMock()
    monkeypatch.setattr(runner.C, "CDLL", MagicMock(side_effect=[acl, lib]))
    monkeypatch.setattr(runner.C, "byref", runner.C.pointer)
    lib.aclsolverCreate.side_effect = create_native
    if stream_created:
        acl.aclrtCreateStream.side_effect = create_native
    else:
        acl.aclrtCreateStream.return_value = 53
    lib.aclsolverSetStream.return_value = 53
    lib.aclsolverDestroy.return_value = 0
    acl.aclrtDestroyStream.return_value = 0
    with pytest.raises(RuntimeError, match="status 53"):
        runner.Solver("test-library")
    assert lib.aclsolverDestroy.call_count == 1
    assert acl.aclrtDestroyStream.call_count == int(stream_created)
