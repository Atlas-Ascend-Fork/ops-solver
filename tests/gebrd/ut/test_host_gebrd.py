# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Compile the real C API with runtime stubs, without loading ACL."""

import ctypes as c
import os
from pathlib import Path
import subprocess

import pytest

OPS = [
    "sgebrd",
    "sorgbr",
    "sgesvda_strided_batched",
    "cgebrd",
    "cungbr",
    "cgesvda_strided_batched",
]


def write_stub(tmp):
    stub = tmp / "stub.cpp"
    stub.write_text("""
#include "cann_ops_solver.h"
#include <cstring>
static int fault = 0;
extern "C" void SetFault(int value) { fault = value; }
#include <map>
static std::map<const void*, size_t> buffers;
extern "C" void RegisterBuffer(void* p,size_t bytes){buffers[p]=bytes;}
extern "C" void RegisterInfo(void* info) { buffers.clear(); if(info) RegisterBuffer(info,sizeof(int)); }
aclError aclrtPointerGetAttributes(const void* p, aclrtPtrAttributes* attr) {
    if (!buffers.count(p)) return 1;
    attr->location.type = ACL_MEM_LOCATION_TYPE_DEVICE;
    attr->location.id = 0;
    return 0;
}
aclError aclrtGetDevice(int32_t* device) { *device = 0; return 0; }
aclError aclrtMemGetAddressRange(void* p, void** base, size_t* size) {
    *base = p;
    *size = buffers.at(p);
    return 0;
}
aclError aclrtPeekAtLastError(aclrtLastErrLevel) { return fault == 4; }
aclError aclrtSynchronizeStream(aclrtStream) { return fault == 2; }
extern "C" void* BoundStream() { return &fault; }
aclsolverStatus_t aclsolverGetStream(aclsolverHandle_t, aclrtStream* stream) {
    if (fault == 1) return ACLSOLVER_STATUS_NOT_INITIALIZED;
    *stream = fault == 5 ? nullptr : BoundStream();
    return ACLSOLVER_STATUS_SUCCESS;
}
aclError aclrtMemcpy(void* dst, size_t, const void* src, size_t n, aclrtMemcpyKind) {
    if (fault == 3) return 1;
    memcpy(dst,src,n);
    return 0;
}
""")
    return stub


@pytest.fixture(scope="module")
def compiled_api(tmp_path_factory):
    root = Path(__file__).resolve().parents[3]
    include = (
        Path(os.getenv("ASCEND_HOME_PATH", "/usr/local/Ascend/latest")) / "include"
    )
    if not (include / "acl/acl.h").exists():
        pytest.skip("requires CANN headers")
    tmp = tmp_path_factory.mktemp("gebrd")
    stub = write_stub(tmp)
    lib = tmp / "probe.so"
    subprocess.run(
        [
            "/usr/bin/g++",
            "-std=c++17",
            "-shared",
            "-fPIC",
            "-I",
            include,
            "-I",
            root / "include",
            *[root / f"src/{op}/arch35/{op}_host.cpp" for op in OPS],
            stub,
            "-I",
            root / "src",
            Path(__file__).with_name("launch_stub.cpp"),
            "-o",
            lib,
        ],
        check=True,
    )
    library = c.CDLL(str(lib))
    library.RegisterInfo.restype = None
    library.RegisterBuffer.argtypes = [c.c_void_p, c.c_size_t]
    library.RegisterBuffer.restype = None
    library.BoundStream.restype = c.c_void_p
    library.LaunchArg.restype = c.c_uint64
    library.LaunchArg.argtypes = [c.c_uint]
    library.ResetLaunch.restype = None
    library.SetFault.restype = None
    return library


@pytest.fixture
def api(compiled_api):
    compiled_api.RegisterInfo(None)
    compiled_api.ResetLaunch()
    compiled_api.SetFault(0)
    return compiled_api


@pytest.mark.parametrize("prefix", ["S", "C"])
@pytest.mark.parametrize("op", ["gebrd", "generate", "gesvdaStridedBatched"])
def test_contract(api, prefix, op):
    if op == "generate":
        op = "orgbr" if prefix == "S" else "ungbr"
        args = [0, 4, 2, 2, None, 4, None]
        bad = 2
    elif op == "gebrd":
        args = [4, 2]
        bad = 0
    else:
        ll = c.c_longlong
        args = [1, 2, 4, 2, None, 4, ll(8), None, ll(2), None, 4, ll(8), None, 2, ll(4)]
        bad = 1
    name = "aclsolverDn" + prefix + op
    query = getattr(api, name + "_bufferSize")
    run = getattr(api, name)
    size = c.c_int(-1)
    tail = [2] if op.startswith("gesvda") else []
    h = c.c_void_p(1)
    assert query(None, *args, c.byref(size), *tail) == 9
    assert query(h, *args, None, *tail) == 3
    invalid = args.copy()
    invalid[bad] = -1
    assert query(h, *invalid, c.byref(size), *tail) == 3
    assert size.value == -1
    assert query(h, *args, c.byref(size), *tail) == 0
    assert size.value == ((16 if prefix == "S" else 14) if tail else 0)
    if tail:
        for i, stride in [(6, 7), (8, 1), (11, 7), (14, 3), (6, 2**62)]:
            invalid = args.copy()
            invalid[i] = ll(stride)
            assert query(h, *invalid, c.byref(size), *tail) == 3
    info = c.c_int(53)
    api.RegisterInfo(c.byref(info))
    if op == "gebrd":
        args.extend([None, 4, None, None, None, None])
    extra = [None, 2] if tail else []
    assert run(h, *args, None, 0, c.byref(info), *extra) == 3
    assert info.value == 53
    if op == "gebrd":
        args[1] = 0
        assert run(h, *args, None, 0, c.byref(info)) == 0
        assert info.value == 0


# Mutate exactly one field from a valid call. A failed query must preserve
# lwork, and a rejected execution must leave all caller storage untouched.
INVALID = {
    "gebrd": {
        "m": -1,
        "n": -1,
        "lda": 3,
        "A": None,
        "D": None,
        "E": None,
        "tauq": None,
        "taup": None,
    },
    "left": {
        "side": 2,
        "m": 1,
        "n": 5,
        "k": -1,
        "lda": 3,
        "A": None,
        "tau": None,
        "too_few": 3,
    },
    "right": {
        "side": 2,
        "m": 5,
        "n": 1,
        "k": -1,
        "lda": 1,
        "A": None,
        "tau": None,
        "too_few": 3,
    },
    "svd": {
        "job": 2,
        "rank": 0,
        "rank_high": 3,
        "m": 1,
        "n": 0,
        "lda": 3,
        "ldu": 3,
        "ldv": 1,
        "sa": 7,
        "ss": 1,
        "su": 7,
        "sv": 3,
        "batches": -1,
        "A": None,
        "S": None,
        "U": None,
        "V": None,
        **{key + "_overflow": 2**62 for key in ("sa", "ss", "su", "sv")},
        **{key + "_negative": -1 for key in ("sa", "ss", "su", "sv")},
    },
}


def mutations():
    for op, fields in INVALID.items():
        for key, value in {**fields, "handle": None, "info": None, "lwork": -1}.items():
            yield pytest.param(op, key, value, id=f"L2_{op}_{key}")


def rejection_params(op, prefix, ptr):
    p = dict(handle=c.c_void_p(1), info=ptr(7), lwork=0, A=ptr(0), m=4, n=2, lda=4)
    if op == "gebrd":
        suffix = "gebrd"
        p.update(D=ptr(1), E=ptr(2), tauq=ptr(3), taup=ptr(4))
        fields = "m n A lda D E tauq taup"
    elif op == "svd":
        suffix = "gesvdaStridedBatched"
        p.update(
            job=1,
            rank=2,
            sa=8,
            S=ptr(1),
            ss=2,
            U=ptr(2),
            ldu=4,
            su=8,
            V=ptr(3),
            ldv=2,
            sv=4,
            batches=2,
        )
        fields = "job rank m n A lda sa S ss U ldu su V ldv sv"
    else:
        suffix = "orgbr" if prefix == "S" else "ungbr"
        p.update(side=int(op == "right"), k=2, tau=ptr(1))
        if op == "right":
            p.update(m=2, n=4, lda=2)
        fields = "side m n k A lda tau"
    return p, suffix, fields


@pytest.mark.parametrize("prefix", ["S", "C"])
@pytest.mark.parametrize("op,key,value", list(mutations()))
def test_reject(api, prefix, op, key, value):
    raw = (c.c_int * 512)(*([53] * 512))
    before = bytes(raw)

    def ptr(i):
        return c.byref(raw, 256 * i)

    p, suffix, fields = rejection_params(op, prefix, ptr)
    field = "k" if key == "too_few" else key.split("_")[0]
    p[field] = value
    args = [
        c.c_longlong(p[f]) if f in ("sa", "ss", "su", "sv") else p[f]
        for f in fields.split()
    ]
    name = "aclsolverDn" + prefix + suffix
    expected = 9 if key == "handle" else 3
    query_field = key != "lwork" and not (op == "gebrd" and key == "lda")
    if query_field and (value is not None or key == "handle"):
        tail = [p["batches"]] if op == "svd" else []
        size = c.c_int(53)
        qargs = args[:2] if op == "gebrd" else args
        assert (
            getattr(api, name + "_bufferSize")(
                p["handle"], *qargs, c.byref(size), *tail
            )
            == expected
        )
        assert size.value == 53
    tail = [None, p["batches"]] if op == "svd" else []
    assert (
        getattr(api, name)(p["handle"], *args, None, p["lwork"], p["info"], *tail)
        == expected
    )
    assert bytes(raw) == before


@pytest.mark.parametrize("prefix", ["S", "C"])
@pytest.mark.parametrize("op", ["gebrd", "left", "right", "svd"])
@pytest.mark.parametrize("unbound", [False, True])
def test_empty(api, prefix, op, unbound):
    if unbound:
        api.SetFault(5)
    h = c.c_void_p(1)
    info = c.c_int(53)
    api.RegisterInfo(c.byref(info))
    end = [None, 0, c.byref(info)]
    if op == "gebrd":
        suffix = "gebrd"
        args = [0, 3, None, 1, None, None, None, None]
    elif op == "svd":
        suffix = "gesvdaStridedBatched"
        ll = c.c_longlong
        args = [1, 1, 1, 1, None, 1, ll(1), None, ll(1), None, 1, ll(1), None, 1, ll(1)]
        end.extend([None, 0])
    else:
        suffix = "orgbr" if prefix == "S" else "ungbr"
        args = (
            [0, 4, 0, 0, None, 4, None] if op == "left" else [1, 0, 4, 0, None, 1, None]
        )
    status = getattr(api, "aclsolverDn" + prefix + suffix)(h, *args, *end)
    assert status == (3 if unbound else 0)
    assert info.value == (53 if unbound or op == "svd" else 0)
    assert api.LaunchCount() == 0


@pytest.mark.parametrize("prefix", ["S", "C"])
@pytest.mark.parametrize(
    "fault,status", [(1, 1), (2, 5), (3, 5)], ids=["stream", "sync", "copy"]
)
def test_runtime_failure(api, prefix, fault, status):
    # The empty reduction still synchronizes and writes devInfo, without LAPACKE.
    name = "aclsolverDn" + prefix + "gebrd"
    h = c.c_void_p(1)
    size, info = c.c_int(-1), c.c_int(53)
    api.RegisterInfo(c.byref(info))
    api.SetFault.restype = None
    api.SetFault(fault)
    try:
        assert getattr(api, name + "_bufferSize")(h, 0, 1, c.byref(size)) == 0
        assert size.value == 0
        assert (
            getattr(api, name)(
                h, 0, 1, None, 1, None, None, None, None, None, 0, c.byref(info)
            )
            == status
        )
        assert info.value == 53
    finally:
        api.SetFault(0)


@pytest.mark.parametrize("prefix,width", [("S", 1), ("C", 2)])
@pytest.mark.parametrize("batch", [0, 1, 2, 31, 32])
def test_workspace_limit(api, prefix, width, batch):
    """The workspace count is signed int even though strides are int64."""
    query = getattr(api, "aclsolverDn" + prefix + "gesvdaStridedBatched_bufferSize")
    extra = (1 + batch + width - 1) // width
    limit = 2**31 - 1 - 1 - extra
    for m in (limit, limit + 1):
        size = c.c_int(-1)
        ll = c.c_longlong
        result = query(
            c.c_void_p(1),
            0,
            1,
            m,
            1,
            None,
            m,
            ll(m),
            None,
            ll(1),
            None,
            1,
            ll(0),
            None,
            1,
            ll(0),
            c.byref(size),
            batch,
        )
        if batch == 0:
            assert (result, size.value) == (0, 0)
        elif m == limit:
            assert (result, size.value) == (0, 2**31 - 1)
        else:
            assert (result, size.value) == (3, -1)


def check_launch(api, op, *args):
    expected = [op, api.BoundStream()]
    for arg in args:
        if isinstance(arg, c.Array):
            expected.append(c.addressof(arg))
        else:
            expected.append(0 if arg is None else arg)
    assert api.LaunchCount() == 1
    assert [api.LaunchArg(i) for i in range(len(expected))] == expected


def svd_args(prefix, buffers, shape, leading, strides, batches, vectors, residual):
    """Map the public API layout to the independently checked kernel argument order."""
    a, s, u, v, work, info = buffers
    m, n, rank = shape
    lda, ldu, ldv = leading
    sa, ss, su, sv = map(c.c_longlong, strides)
    args = [vectors, rank, m, n, a, lda, sa, s, ss, u, ldu, su, v, ldv, sv]
    code = 2 if prefix == "S" else 5
    flags = [batches, vectors, int(residual is not None)]
    expected = [code, *buffers, *shape, *leading, *flags, *strides]
    return args, expected


def dispatch_args(prefix, op, scenario, allocate, a, shape, width, info):
    m, n, ld = shape
    name = "aclsolverDn" + prefix
    code = 0 if prefix == "S" else 3
    work, size, tail = None, 0, []
    if op == "gebrd":
        name += "gebrd"
        d, e, q, p = allocate(2, 1), allocate(1, 1), allocate(2), allocate(2)
        args = [m, n, a, ld, d, e, q, p]
        expected = [code, a, d, e, q, p, info, m, n, ld]
    elif op in ("left", "right"):
        name += "orgbr" if prefix == "S" else "ungbr"
        side, k, tau = int(op == "right"), 1, allocate(1)
        args = [side, m, n, k, a, ld, tau]
        expected = [code + 1, a, tau, info, m, n, ld, k, side]
    else:
        name += "gesvdaStridedBatched"
        vectors = int(op == "svd")
        rank, batches, ldu, ldv = 1, 3, 6, 7
        sa, ss, su, sv = 13, 8, 11, 12
        if scenario not in ("short", "host_pointer"):
            a = allocate(sa * batches)
        s = allocate(ss * batches, 1)
        u = allocate(su * batches) if vectors else None
        v = allocate(sv * batches) if vectors else None
        size = (m + n) * n + (n + batches + width - 1) // width
        work = allocate(size)
        tail = [None, batches]
        args, expected = svd_args(
            prefix,
            (a, s, u, v, work, info),
            (m, n, rank),
            (ld, ldu, ldv),
            (sa, ss, su, sv),
            batches,
            vectors,
            None,
        )
    return name, args, expected, (work, size, tail), a


@pytest.mark.parametrize("prefix", ["S", "C"])
@pytest.mark.parametrize("op", ["gebrd", "left", "right", "svd", "values"])
@pytest.mark.parametrize(
    "scenario", ["valid", "launch_error", "alias", "short", "host_pointer", "unbound"]
)
def test_dispatch(api, prefix, op, scenario):
    width = 1 if prefix == "S" else 2
    storage = []

    def allocate(count, components=width):
        arr = (c.c_float * (count * components))()
        storage.append(arr)
        api.RegisterBuffer(arr, c.sizeof(arr))
        return arr

    h = c.c_void_p(1)
    m, n, ld = (2, 4, 3) if op == "right" else (4, 2, 5)
    a = allocate(ld * n)
    if scenario == "short":
        api.RegisterBuffer(a, ((n - 1) * ld + m) * width * 4 - 1)
    if scenario == "host_pointer":
        a = (c.c_float * 64)()
    info = allocate(3, 1)
    info[0] = 53
    name, args, expected, (work, size, tail), a = dispatch_args(
        prefix, op, scenario, allocate, a, (m, n, ld), width, info
    )
    if scenario == "launch_error":
        api.SetFault(4)
    elif scenario == "unbound":
        api.SetFault(5)
    status = getattr(api, name)(
        h, *args, work, size, a if scenario == "alias" else info, *tail
    )
    assert info[0] == 53
    if scenario in ("valid", "launch_error"):
        assert status == (5 if scenario == "launch_error" else 0)
        check_launch(api, *expected)
    else:
        assert status == 3
        assert api.LaunchCount() == 0


@pytest.mark.parametrize("prefix", ["S", "C"])
@pytest.mark.parametrize("fault", [0, 2, 3, 4])
def test_residual_readback(api, prefix, fault):
    width = 1 if prefix == "S" else 2
    a, s, work, info = [(c.c_float * 64)() for _ in range(4)]
    for arr in (a, s, work, info):
        api.RegisterBuffer(arr, c.sizeof(arr))
    residual = (c.c_double * 3)(-1, -1, -7)
    api.SetFault(fault)
    args, expected = svd_args(
        prefix,
        (a, s, None, None, work, info),
        (4, 2, 1),
        (4, 1, 1),
        (8, 1, 0, 0),
        2,
        0,
        residual,
    )
    run = getattr(api, "aclsolverDn" + prefix + "gesvdaStridedBatched")
    status = run(c.c_void_p(1), *args, work, 12 + 4 // width, info, residual, 2)
    check_launch(api, *expected)
    assert status == (5 if fault else 0)
    assert list(residual) == ([-1, -1, -7] if fault else [0.25, 0.5, -7])


@pytest.mark.parametrize("prefix", ["S", "C"])
def test_launch_wide_strides(api, prefix):
    # One matrix permits strides above UINT32_MAX without allocating the gaps.
    a, s, u, v, work, info = [(c.c_float * 64)() for _ in range(6)]
    for arr in (a, s, u, v, work, info):
        api.RegisterBuffer(arr, c.sizeof(arr))
    strides = [(i << 32) + i for i in range(1, 5)]
    args, expected = svd_args(
        prefix,
        (a, s, u, v, work, info),
        (4, 3, 2),
        (5, 6, 7),
        strides,
        1,
        1,
        None,
    )
    run = getattr(api, "aclsolverDn" + prefix + "gesvdaStridedBatched")
    status = run(c.c_void_p(1), *args, work, 25, info, None, 1)
    assert status == 0
    check_launch(api, *expected)
