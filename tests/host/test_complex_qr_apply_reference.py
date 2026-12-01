# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""evaluate_apply 锚定同反射器：Cunmqr 校验不再只以设备 Cungqr 输出为期望（#765）。"""

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.linalg.lapack import cgeqrf, cungqr, cunmqr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "test" / "common" / "complex_qr"))

import numerical_checks as nc  # noqa: E402


class Memory:
    """假设备内存：按句柄存取字节，download 按列主序解释。"""

    def __init__(self):
        self.slots = []

    def alloc(self, nbytes):
        return self._store(np.zeros(max(int(nbytes), 32), dtype=np.uint8))

    def upload(self, array):
        order = "F" if array.flags.f_contiguous else "C"
        return self._store(np.frombuffer(array.tobytes(order=order), dtype=np.uint8))

    def download(self, ptr, shape, dtype=np.complex64):
        count = int(np.prod(shape)) * np.dtype(dtype).itemsize
        return (
            self.slots[ptr][:count]
            .view(dtype)
            .reshape(shape, order="F")
            .copy(order="F")
        )

    def write(self, ptr, array):
        raw = np.frombuffer(array.tobytes(order="F"), dtype=np.uint8)
        self.slots[ptr][: raw.size] = raw

    def _store(self, raw):
        self.slots.append(np.array(raw, dtype=np.uint8, copy=True))
        return len(self.slots) - 1


def _device_q(qr, tau, order, phase):
    a = np.zeros((order, order), np.complex64, order="F")
    reflectors = len(tau)
    a[:, :reflectors] = qr[:, :reflectors]
    q = cungqr(a, tau.astype(np.complex64))[0]
    if not phase:
        return q
    # 列符号翻转 Q·diag(±1)：仍酉，但不再是反射器隐含的 Q
    signs = np.where(np.arange(order) % 2 == 1, -1, 1).astype(np.float32)
    return q @ np.diag(signs).astype(np.complex64)


class FakeDevice:
    """LAPACK 驱动的假设备：upload/download/run 协议同 runtime.Runtime。"""

    def __init__(self, phase):
        self.phase = phase
        self.memory = Memory()
        self.qr = None
        self.tau = None
        self.q = None

    def alloc(self, nbytes):
        return self.memory.alloc(nbytes)

    def upload(self, array):
        return self.memory.upload(array)

    def download(self, ptr, shape, dtype=np.complex64):
        return self.memory.download(ptr, shape, dtype)

    def factor(self, rt, original, ld):
        # 返回约定同 nc.device_factor：(da, dt, qr, tau)
        qr, tau, _, _ = cgeqrf(original)
        self.qr = qr.astype(np.complex64)
        self.tau = tau.astype(np.complex64)
        return (
            self.upload(nc.pad(self.qr, ld)),
            self.upload(self.tau),
            self.qr,
            self.tau,
        )

    def generate(self, rt, qr, tau, n, ld):
        # 返回约定同 nc.device_q：设备 Cungqr 的输出
        self.q = _device_q(qr, tau, n, self.phase)
        return self.q

    def run(self, name, args):
        side, trans, m, n, k, da, lda, dt, dc, ldc = args
        full = self.download(dc, (ldc, n))
        c = full[:m].copy(order="F")
        if self.phase:
            # 共用错误：按设备 Cungqr 的 Q·D 施加，而非反射器隐含的 Q
            q = self.q.conj().T if trans == 2 else self.q.T if trans == 1 else self.q
            out = q @ c if side == 0 else c @ q
        else:
            tag = b"L" if side == 0 else b"R"
            op = {0: b"N", 1: b"T", 2: b"C"}[trans]
            out = cunmqr(tag, op, self.qr, self.tau, c, 64)[0]
        full[:m] = out.astype(np.complex64)
        self.memory.write(dc, full)


def _install(monkeypatch, phase):
    device = FakeDevice(phase)
    monkeypatch.setattr(nc, "device_factor", device.factor)
    monkeypatch.setattr(nc, "device_q", device.generate)
    return device


def _cases():
    cases = []
    for side in (0, 1):
        for trans in (0, 2):
            cases.append(dict(m=9, n=7, k=6, side=side, trans=trans, lda=11, ldc=13))
    return cases


def test_evaluate_apply_accepts_faithful_device(monkeypatch):
    device = _install(monkeypatch, phase=False)
    for case in _cases():
        observed, cpu, factor, floor = nc.evaluate_apply(
            device, case, np.random.default_rng(7)
        )
        assert observed <= max(factor * cpu, floor)


def test_evaluate_apply_rejects_shared_unitary_error(monkeypatch):
    # 两内核共用 Q·diag(±1)：Cunmqr 输出与「设备 Q 作用于 C」逐元素一致，旧口径下
    # 比值恒小于限值；锚定同反射器后必须拒绝
    device = _install(monkeypatch, phase=True)
    for case in _cases():
        with pytest.raises(AssertionError, match="Not equal to tolerance"):
            nc.evaluate_apply(device, case, np.random.default_rng(7))
