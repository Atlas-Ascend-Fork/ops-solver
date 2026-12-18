# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Shared ACL runtime for independent and integration tests."""

import ctypes as ct
import hashlib
import numpy as np
from test_support import require


def check(status):
    if status:
        raise RuntimeError(f"runtime/solver status: {status}")


class Runtime:
    def __init__(self, library, device, *, observe_outputs=False):
        self.acl = ct.CDLL("libascendcl.so", mode=ct.RTLD_GLOBAL)
        self.lib = ct.CDLL(library)
        p, i, z = ct.c_void_p, ct.c_int, ct.c_size_t
        signatures = {
            "aclInit": [p],
            "aclrtSetDevice": [i],
            "aclrtMalloc": [ct.POINTER(p), z, i],
            "aclrtFree": [p],
            "aclrtMemcpy": [p, z, p, z, i],
            "aclrtSynchronizeDevice": [],
            "aclrtResetDevice": [i],
            "aclFinalize": [],
            "aclrtCreateStream": [ct.POINTER(p)],
            "aclrtDestroyStream": [p],
        }
        for name, args in signatures.items():
            getattr(self.acl, name).argtypes = args
        signatures = {
            "aclsolverCreate": [ct.POINTER(p)],
            "aclsolverDestroy": [p],
            "aclsolverSetStream": [p, p],
            "aclsolverCgeqrf_bufferSize": [p, i, i, p, i, p],
            "aclsolverCgeqrf": [p, i, i, p, i, p, p, i, p],
            "aclsolverCungqr_bufferSize": [p, i, i, i, p, i, p, p],
            "aclsolverCungqr": [p, i, i, i, p, i, p, p, i, p],
            "aclsolverCunmqr_bufferSize": [p, i, i, i, i, i, p, i, p, p, i, p],
            "aclsolverCunmqr": [p, i, i, i, i, i, p, i, p, p, i, p, i, p],
            "aclsolverCCgels_bufferSize": [p, i, i, i, p, i, p, i, p, i, p, p],
            "aclsolverCCgels": [p, i, i, i, p, i, p, i, p, i, p, z, p, p],
        }
        for name, args in signatures.items():
            getattr(self.lib, name).argtypes = args
        check(self.acl.aclInit(None))
        check(self.acl.aclrtSetDevice(device))
        self.device = device
        self.handle = p()
        check(self.lib.aclsolverCreate(ct.byref(self.handle)))
        self.stream = p()
        check(self.acl.aclrtCreateStream(ct.byref(self.stream)))
        check(self.lib.aclsolverSetStream(self.handle, self.stream))
        self.allocations = []
        self.observed = [] if observe_outputs else None

    def alloc(self, nbytes):
        if nbytes < 0:
            raise ValueError(f"nbytes must be non-negative, got {nbytes}")
        ptr = ct.c_void_p()
        check(self.acl.aclrtMalloc(ct.byref(ptr), max(nbytes, 32), 0))
        self.allocations.append(ptr)
        return ptr

    def upload(self, array):
        require(
            array.flags.f_contiguous or array.flags.c_contiguous,
            "array.flags.f_contiguous or array.flags.c_contiguous",
        )
        ptr = self.alloc(array.nbytes)
        check(
            self.acl.aclrtMemcpy(ptr, array.nbytes, array.ctypes.data, array.nbytes, 1)
        )
        return ptr

    def download(self, ptr, shape, dtype=np.complex64):
        check(self.acl.aclrtSynchronizeDevice())
        out = np.empty(shape, dtype=dtype, order="F")
        check(self.acl.aclrtMemcpy(out.ctypes.data, out.nbytes, ptr, out.nbytes, 2))
        if self.observed is not None:
            self.observed.append(hashlib.sha256(out.tobytes()).hexdigest())
        return out

    def free_all(self):
        first_error = None
        while self.allocations:
            ptr = self.allocations.pop()
            try:
                check(self.acl.aclrtFree(ptr))
            except RuntimeError as err:
                if first_error is None:
                    first_error = err
        if first_error is not None:
            raise first_error

    def close(self):
        handle, self.handle = self.handle, None
        stream, self.stream = self.stream, None
        device, self.device = self.device, None
        steps = [self.free_all]
        if handle is not None:
            steps.append(lambda: check(self.lib.aclsolverDestroy(handle)))
        if stream is not None:
            steps.append(lambda: check(self.acl.aclrtDestroyStream(stream)))
        if device is not None:
            steps.append(lambda: check(self.acl.aclrtResetDevice(device)))
            steps.append(lambda: check(self.acl.aclFinalize()))
        first_error = None
        for step in steps:
            try:
                step()
            except Exception as err:
                if first_error is None:
                    first_error = err
        if first_error is not None:
            raise first_error

    def run(self, name, args, byte_workspace=False):
        length = ct.c_size_t() if byte_workspace else ct.c_int()
        query = [self.handle, *args]
        if name == "aclsolverCgeqrf":
            query.pop()  # TAU is an execution output, not a bufferSize argument.
        if byte_workspace:
            query.append(None)
        check(getattr(self.lib, name + "_bufferSize")(*query, ct.byref(length)))
        work = self.alloc(length.value * (1 if byte_workspace else 8))
        info = self.upload(np.array([-999], dtype=np.int32))
        niter = ct.c_int(-999)
        extra = [ct.byref(niter)] if byte_workspace else []
        check(
            getattr(self.lib, name)(
                self.handle, *args, work, length.value, *extra, info
            )
        )
        require(
            self.download(info, (1,), np.int32)[0] == 0,
            "self.download(info, (1,), np.int32)[0] == 0",
        )
        if byte_workspace:
            require(niter.value >= 0, "CCgels did not write a valid Host niter")
            if self.observed is not None:
                self.observed.append(hashlib.sha256(bytes(niter)).hexdigest())
