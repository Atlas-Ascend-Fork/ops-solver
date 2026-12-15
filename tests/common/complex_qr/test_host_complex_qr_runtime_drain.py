# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Complex QR 共享运行时的 Device 内存回收与分配长度守卫（#568）。"""

import ctypes as ct
from types import SimpleNamespace

import pytest

import runtime


class FreeRecorder:
    """aclrtFree 桩：记录释放顺序，并让指定地址的释放失败。"""

    def __init__(self, failing=None):
        self.freed = []
        self.failing = failing

    def __call__(self, pointer):
        self.freed.append(pointer.value)
        return 17 if pointer.value == self.failing else 0


def accept_malloc(_pointer, _nbytes, _policy):
    """aclrtMalloc 桩：直接返回成功，用例只关心是否发起了分配。"""
    return 0


def make_runtime(addresses, failing=None):
    """跳过会加载 ACL 库的 __init__，直接给 Runtime 预置 Device 分配列表。"""
    instance = runtime.Runtime.__new__(runtime.Runtime)
    instance.acl = SimpleNamespace(
        aclrtFree=FreeRecorder(failing), aclrtMalloc=accept_malloc
    )
    instance.allocations = [ct.c_void_p(address) for address in addresses]
    return instance


def test_free_all_drains_every_allocation_when_one_free_fails():
    # #568：某次 aclrtFree 失败时仍须释放其余分配（否则设备内存泄漏），最后抛出首个错误
    instance = make_runtime([1, 2, 3], failing=2)

    with pytest.raises(RuntimeError, match="status: 17"):
        instance.free_all()
    assert instance.acl.aclrtFree.freed == [3, 2, 1]
    assert instance.allocations == []


def test_free_all_releases_in_reverse_order_and_forgets_them():
    instance = make_runtime([1, 2, 3])

    instance.free_all()
    assert instance.acl.aclrtFree.freed == [3, 2, 1]
    assert instance.allocations == []


def test_alloc_rejects_negative_size():
    # #568：负数长度此前被 max(nbytes, 32) 静默夹成 32 字节的分配
    instance = make_runtime([])

    with pytest.raises(ValueError, match="non-negative"):
        instance.alloc(-16)
    assert instance.allocations == []
