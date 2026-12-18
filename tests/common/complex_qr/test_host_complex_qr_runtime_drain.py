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


def make_closable_runtime(addresses, *, failing_free=None, failing_steps=None):
    """构造带完整 teardown 桩的 Runtime，记录 close 阶段所有释放调用。"""
    failing_steps = failing_steps or {}
    events = []

    def record(name, arg=None):
        events.append((name, arg))
        return failing_steps.get(name, 0)

    def destroy_stream(stream):
        return record("destroy_stream", stream.value)

    def reset_device(device):
        return record("reset_device", device)

    def finalize():
        return record("finalize")

    def destroy_handle(handle):
        return record("destroy_handle", handle.value)

    instance = make_runtime(addresses, failing=failing_free)
    instance.acl.aclrtDestroyStream = destroy_stream
    instance.acl.aclrtResetDevice = reset_device
    instance.acl.aclFinalize = finalize
    instance.lib = SimpleNamespace(aclsolverDestroy=destroy_handle)
    instance.handle = ct.c_void_p(10)
    instance.stream = ct.c_void_p(20)
    instance.device = 0
    return instance, events


def _assert_closed_and_released(instance, events):
    assert instance.acl.aclrtFree.freed == [2, 1]
    assert events == [
        ("destroy_handle", 10),
        ("destroy_stream", 20),
        ("reset_device", 0),
        ("finalize", None),
    ]
    assert instance.allocations == []
    assert instance.handle is None
    assert instance.stream is None
    assert instance.device is None


def test_close_releases_all_acl_resources_when_teardown_steps_fail():
    instance, events = make_closable_runtime(
        [1, 2], failing_free=2, failing_steps={"destroy_stream": 33}
    )

    with pytest.raises(RuntimeError, match="status: 17"):
        instance.close()
    _assert_closed_and_released(instance, events)


def test_close_is_idempotent_after_handles_cleared():
    instance, events = make_closable_runtime([1])

    instance.close()
    assert len(events) == 4
    instance.close()
    assert len(events) == 4


@pytest.mark.parametrize(
    "failing_step",
    ["destroy_handle", "destroy_stream", "reset_device", "finalize"],
)
def test_close_continues_teardown_when_single_acl_step_fails(failing_step):
    instance, events = make_closable_runtime([1, 2], failing_steps={failing_step: 41})

    with pytest.raises(RuntimeError, match="status: 41"):
        instance.close()
    _assert_closed_and_released(instance, events)


def test_close_after_failure_is_noop():
    instance, events = make_closable_runtime([1], failing_steps={"destroy_stream": 33})

    with pytest.raises(RuntimeError, match="status: 33"):
        instance.close()
    assert len(events) == 4
    instance.close()
    assert len(events) == 4
