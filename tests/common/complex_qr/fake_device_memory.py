# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Byte-addressable memory for the simulated complex QR device."""

import numpy as np


class FakeDeviceMemory:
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
