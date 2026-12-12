# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""device_factor 的 devInfo 哨兵：算子不写 info 时不得凭新分配内存判过（#782）。"""

import ctypes as ct
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.linalg.lapack import cgeqrf

import numerical_checks as nc
from fake_device_memory import FakeDeviceMemory


class FakeCtypes:
    """替换 numerical_checks 的 ctypes：byref 直接传 c_int 本体，假库可回填。"""

    c_int = ct.c_int

    @staticmethod
    def byref(value):
        return value


class FakeDevice(FakeDeviceMemory):
    """LAPACK 驱动的 Cgeqrf 假设备：写回 A/tau，writes_info=False 时不写 devInfo。"""

    def __init__(self, writes_info):
        super().__init__()
        self.handle = ct.c_void_p(1)
        self.writes_info = writes_info
        symbols = {
            "aclsolverCgeqrf_bufferSize": self.buffer_size,
            "aclsolverCgeqrf": self.factor,
        }
        # runtime/numerical_checks 以 getattr(lib, ACL 符号名) 取函数
        self.lib = SimpleNamespace(**symbols)

    @staticmethod
    def buffer_size(h, m, n, da, ld, length):
        length.value = 64
        return 0

    def factor(self, h, m, n, da, ld, dt, work, lwork, info):
        full = self.download(da, (ld, n))
        qr, tau, _, _ = cgeqrf(full[:m].copy(order="F"))
        full[:m] = qr.astype(np.complex64)
        self.write(da, full)
        self.write(dt, tau.astype(np.complex64))
        if self.writes_info:
            self.write(info, np.array([0], np.int32))
        return 0


@pytest.mark.parametrize("m,n", [(3, 3), (5, 2), (2, 5)])
def test_device_factor_rejects_unwritten_devinfo(monkeypatch, m, n):
    monkeypatch.setattr(nc, "ct", FakeCtypes)
    device = FakeDevice(writes_info=False)
    original = np.eye(m, n, dtype=np.complex64) * 2
    with pytest.raises(AssertionError, match="devInfo"):
        nc.device_factor(device, original, m + 2)


@pytest.mark.parametrize("m,n", [(3, 3), (5, 2), (2, 5)])
def test_device_factor_accepts_written_zero_devinfo(monkeypatch, m, n):
    monkeypatch.setattr(nc, "ct", FakeCtypes)
    device = FakeDevice(writes_info=True)
    original = np.eye(m, n, dtype=np.complex64) * 2
    _, _, qr, tau = nc.device_factor(device, original, m + 2)
    assert qr.shape == (m, n) and tau.shape == (min(m, n),)
