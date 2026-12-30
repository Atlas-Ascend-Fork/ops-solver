# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Run against a built library and a real ACL device."""

import csv
import logging
import ctypes as c
from time import perf_counter_ns
import os
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(scope="module")
def runtime():
    lib = c.CDLL(
        str(Path(os.getenv("SOLVER_BUILD", "build")).resolve() / "libops_solver.so")
    )
    device = int(os.getenv("DEVICE_ID", "0"))
    h, stream = c.c_void_p(), c.c_void_p()
    np.testing.assert_equal(lib.aclInit(None), 0)
    np.testing.assert_equal(lib.aclrtSetDevice(device), 0)
    np.testing.assert_equal(lib.aclrtCreateStream(c.byref(stream)), 0)
    np.testing.assert_equal(lib.aclsolverCreate(c.byref(h)), 0)
    np.testing.assert_equal(lib.aclsolverSetStream(h, stream), 0)
    yield lib, h
    np.testing.assert_equal(lib.aclsolverDestroy(h), 0)
    np.testing.assert_equal(lib.aclrtDestroyStream(stream), 0)
    np.testing.assert_equal(lib.aclrtResetDevice(device), 0)
    np.testing.assert_equal(lib.aclFinalize(), 0)


@pytest.fixture
def buffers(runtime):
    lib, _ = runtime
    arrays = {}

    def put(x):
        x = np.ascontiguousarray(x)
        p = c.c_void_p()
        np.testing.assert_equal(lib.aclrtMalloc(c.byref(p), x.nbytes, 0), 0)
        arrays[p.value] = x
        np.testing.assert_equal(
            lib.aclrtMemcpy(p, x.nbytes, c.c_void_p(x.ctypes.data), x.nbytes, 1), 0
        )
        return p

    def get(p):
        np.testing.assert_equal(lib.aclrtSynchronizeDevice(), 0)
        x = np.empty_like(arrays[p.value])
        np.testing.assert_equal(
            lib.aclrtMemcpy(c.c_void_p(x.ctypes.data), x.nbytes, p, x.nbytes, 2), 0
        )
        return x

    yield put, get
    for ptr in arrays:
        np.testing.assert_equal(lib.aclrtFree(c.c_void_p(ptr)), 0)


LARGE = [
    (64, 64),
    (128, 128),
    (256, 256),
    (256, 64),
    (512, 64),
    (1024, 32),
    (2048, 32),
    (4096, 16),
]
SPECIAL = [
    "zero",
    "deficient",
    "repeated",
    "tiny",
    "negative",
    "ordered",
    "small",
    "huge",
]
TYPES = [np.float32, np.complex64]


def matrix(m, n, dtype, kind, batch=0):
    rng = np.random.default_rng([199, m, n, batch])
    x = rng.standard_normal((m, n))
    if dtype == np.complex64:
        x = x + 1j * rng.standard_normal((m, n))
    x = x.astype(dtype)
    r = min(m, n)
    if kind == "deficient":
        x[:, -1] = x[:, 0]
    elif kind in ("small", "huge"):
        x *= 1e-18 if kind == "small" else 1e18
    elif kind != "random":
        x.fill(0)
        diag = {
            "zero": [0, 0, 0],
            "repeated": [3, 3, 1],
            "tiny": [1, 1e-25, 0],
            "negative": [1, -1e-6, 2],
            "ordered": [1, 3, 2],
            "diag": np.arange(1, r + 1) * (batch + 1),
        }
        diagonal = diag.get(kind)
        if diagonal is None:
            raise ValueError(f"Unknown matrix kind: {kind}")
        np.fill_diagonal(x, diagonal)
        if dtype == np.complex64:
            x *= 1j
    return x


def check(actual, expected, metric):
    actual, expected = [np.asarray(z, dtype=np.complex128) for z in (actual, expected)]
    scale = np.linalg.norm(expected)
    error = np.linalg.norm(actual - expected) / (scale or 1)
    logging.info("%s %s", metric, error)
    if not (error < 2e-05):
        pytest.fail(metric)


def query(fn, *args, tail=()):
    count = c.c_int(-1)
    np.testing.assert_equal(fn(*args, c.byref(count), *tail), 0)
    if not tail:
        np.testing.assert_equal(count.value, 0)
    return count.value


def execute(lib, name, *args):
    """Optional synchronized API latency, excluding input generation and NumPy."""
    path = os.environ.get("SOLVER_TIMINGS")
    fn = getattr(lib, name)
    if not path:
        np.testing.assert_equal(fn(*args), 0)
        return
    stream = c.c_void_p()
    np.testing.assert_equal(lib.aclsolverGetStream(args[0], c.byref(stream)), 0)
    np.testing.assert_equal(lib.aclrtSynchronizeStream(stream), 0)
    start = perf_counter_ns()
    np.testing.assert_equal(fn(*args), 0)
    np.testing.assert_equal(lib.aclrtSynchronizeStream(stream), 0)
    elapsed = perf_counter_ns() - start
    with open(path, "a", newline="") as output:
        csv.writer(output).writerow([os.environ["PYTEST_CURRENT_TEST"], name, elapsed])


def numeric_case(batch, group, mask):
    r = 2 + mask % 16 + (mask // 16) * 2
    shapes = (
        [
            (r, r),
            (r + 1, r),
            (2 * r, r),
            (r, 1),
            (31, r),
            (32, r),
            (33, r),
            (65, r),
        ]
        if batch
        else [
            (r, r),
            (r + 1, r),
            (r, r + 1),
            (1, r),
            (r, 1),
            (32, r),
            (r, 32),
            (3 + r // 2, r + 5),
        ]
    )
    m, n = shapes[group]
    kind = "diag" if mask & 8 else "random"
    option = (mask >> 1) & 1
    if batch:
        option = max(1, n // 2) if option else n
    pad = (mask >> 2) & 1
    if not batch:
        pad += 2 * ((mask >> 4) & 1)
        if mask & 32:
            kind = "small" if mask & 8 else "huge"
    return pytest.param(
        m,
        n,
        mask & 1,
        option,
        pad,
        kind,
        id=f"L1_{64 * group + mask:03}_{m}x{n}_{kind}",
    )


def numeric_cases(batch):
    for group in range(8):
        for mask in range(64):
            yield numeric_case(batch, group, mask)
    for m, n in [(1, 1), (6, 3), (4, 4), (65, 32)] + ([] if batch else [(3, 5)]):
        yield pytest.param(
            m, n, int(batch), n if batch else 0, 1, "random", id=f"L0_{m}x{n}"
        )
    if batch:
        for job, rank in [(1, 1), (1, 3), (0, 2)]:
            yield pytest.param(
                7, 3, job, rank, 1, "random", id=f"L0_7x3_job{job}_rank{rank}"
            )
    for kind in SPECIAL:
        yield pytest.param(
            5, 3, int(batch), 3 if batch else 0, 1, kind, id=f"L0_{kind}"
        )
    for m, n in LARGE:
        yield pytest.param(
            m, n, int(batch), n if batch else 0, 1, "random", id=f"large_{m}x{n}"
        )


def batch_l0_cases():
    # Exercise odd Jacobi rings, padded columns and the single-block UB path.
    for n in (7, 8, 9, 33):
        yield pytest.param(
            65, n, 1, 4, 1, "random", (True, 1, 1), id=f"L0_jacobi_65x{n}"
        )
    # Exercise concurrent GM slots with padded batch outputs.
    for m, n, rank in ((1024, 33, 33), (525, 65, 8)):
        for job in (0, 1):
            yield pytest.param(
                m, n, job, rank, 1, "random", (bool(job), 1, 3),
                id=f"L0_gm_reuse_{m}x{n}_job{job}",
            )
    yield pytest.param(
        4096, 8, 1, 3, 1, "random", (True, 1, 33), id="L0_gm_slot_reuse"
    )
    yield pytest.param(
        1024, 33, 1, 8, 1, "random", (True, 1, 3, "legacy"), id="L0_gm_legacy_workspace"
    )
    # The fixed seeds give a gap below 1% at the truncation boundaries.
    for m, n, rank in ((1024, 32, 9), (1024, 33, 5), (512, 96, 18), (512, 97, 15)):
        yield pytest.param(
            m, n, 1, rank, 1, "random", (True, 1, 1), id=f"L0_polish_{m}x{n}"
        )
    # Reuse a block after the first 32 matrices with and without stride gaps.
    for count, gap in [(33, 0), (65, 1)]:
        yield pytest.param(
            32, 16, 1, 8, 1, "random", (True, gap, count), id=f"L0_reuse_{count}"
        )
    # n=8 straddles the 128 KiB UB limit at m=2039/2040 for complex
    # and m=4087/4088 for real. Check both storage paths with the same API.
    for m in (2039, 2040, 4087, 4088):
        yield pytest.param(
            m, 8, 1, 4, 1, "random", (True, 1, 2), id=f"L0_storage_{m}"
        )


def cases(batch):
    if batch:
        yield from batch_l0_cases()
    else:
        for m, n in ((2048, 8), (8, 2048)):
            yield pytest.param(m, n, 0, 0, 1, "random", id=f"L0_thin_panel_{m}x{n}")
        for n in (15, 16, 17):
            for m, cols in ((n + 3, n), (n, n + 3)):
                yield pytest.param(
                    m, cols, 1, 1, 1, "random", id=f"L0_panel_{m}x{cols}"
                )
    for case in numeric_cases(batch):
        if not batch:
            yield case
            continue
        m, n, job, rank, pad, kind = case.values
        if case.id.startswith("L1_"):
            group, mask = divmod(int(case.id.split("_")[1]), 64)
            # Separate leading dimension padding, inter-batch gap and Host norm.
            norm = bool(mask & 16)
            gap = (mask >> 5) & 1
            count = (1, 2, 3, 4, 16, 32)[(group + mask.bit_count()) % 6]
        else:
            norm, gap = True, 1
            count = 1 if m >= 64 else 2
        yield pytest.param(*case.values, (norm, gap, count), id=case.id)


def generate_factors(runtime, buffers, generate, packed, shape, full, reflectors, info):
    lib, h = runtime
    put, get = buffers
    m, n, pad = shape
    full_q, full_p = full
    q, p = reflectors
    r = min(m, n)
    dtype = packed.dtype
    factors = []
    for side, rows, cols, k, tau in [
        (0, m, m if full_q else r, n, q),
        (1, n if full_p else r, n, m, p),
    ]:
        storage = np.full((cols, rows + pad), -7, dtype)
        if side:
            storage[:, :r] = packed[:, :r]
        else:
            storage[:r, :m] = packed[:r, :m]
        data = put(storage)
        before = get(tau)
        query(
            getattr(lib, generate + "_bufferSize"),
            h,
            side,
            rows,
            cols,
            k,
            None,
            rows + pad,
            None,
        )
        execute(
            lib, generate, h, side, rows, cols, k, data, rows + pad, tau, None, 0, info
        )
        np.testing.assert_array_equal(get(info), [0, -7])
        np.testing.assert_array_equal(get(tau), before)
        result = get(data)
        np.testing.assert_array_equal(result[:, rows:], -7)
        f = result.T[:rows]
        check(
            f @ f.conj().T if side else f.conj().T @ f, np.eye(min(rows, cols)), "orth"
        )
        factors.append(f)
    return factors


@pytest.mark.parametrize("dtype", TYPES)
@pytest.mark.parametrize("m,n,full_q,full_p,pad,kind", list(cases(False)))
def test_reduce(runtime, buffers, dtype, m, n, full_q, full_p, pad, kind):
    lib, h = runtime
    put, get = buffers
    name = "aclsolverDnS" if dtype == np.float32 else "aclsolverDnC"
    generate = name + ("orgbr" if dtype == np.float32 else "ungbr")
    r = min(m, n)
    x = matrix(m, n, dtype, kind)
    ld = m + pad
    a = put(np.pad(x.T, ((0, 0), (0, pad)), constant_values=-7))
    d, e = [put(np.full(r + 1, -7, np.float32)) for _ in range(2)]
    q, p = [put(np.full(r + 1, -7, dtype)) for _ in range(2)]
    info = put(np.array([-1, -7], np.int32))
    query(getattr(lib, name + "gebrd_bufferSize"), h, m, n)
    execute(lib, name + "gebrd", h, m, n, a, ld, d, e, q, p, None, 0, info)
    np.testing.assert_array_equal(get(info), [0, -7])
    packed = get(a)
    np.testing.assert_array_equal(packed[:, m:], -7)
    for ptr, length in [(d, r), (e, r - 1), (q, r), (p, r)]:
        np.testing.assert_array_equal(get(ptr)[length:], -7)
    b = np.diag(get(d)[:r]) + np.diag(get(e)[: r - 1], 1 if m >= n else -1)
    factors = generate_factors(
        runtime, buffers, generate, packed, (m, n, pad), (full_q, full_p), (q, p), info
    )
    reconstructed = factors[0][:, :r] @ b @ factors[1][:r]
    check(reconstructed, x, "recon")
    if kind in ("tiny", "negative"):
        np.testing.assert_allclose(
            reconstructed.diagonal(), x.diagonal(), rtol=2e-5, atol=0
        )


@pytest.mark.parametrize("dtype", TYPES)
@pytest.mark.parametrize("m,n,job,rank,pad,kind,layout", list(cases(True)))
def test_batch(runtime, buffers, dtype, m, n, job, rank, pad, kind, layout):
    want_norm, gap, count, *workspace = layout
    lib, h = runtime
    put, get = buffers
    name = (
        "aclsolverDnS" if dtype == np.float32 else "aclsolverDnC"
    ) + "gesvdaStridedBatched"
    lda, ldu, ldv = m + pad, m + 2 * pad, n + pad
    sa, ss, su, sv = (
        lda * n + 3 * gap,
        rank + gap,
        ldu * rank + gap,
        ldv * rank + 2 * gap,
    )
    x = np.full((count, sa), -7, dtype)
    inputs = x[:, : lda * n].reshape(count, n, lda)[:, :, :m]
    for i in range(count):
        inputs[i] = matrix(m, n, dtype, kind, i).T
    a = put(x)
    s = put(np.full((count, ss), -7, np.float32))
    u = put(np.full((count, su), -7, dtype)) if job else None
    v = put(np.full((count, sv), -7, dtype)) if job else None
    info = put(np.full(count + 1, -7, np.int32))
    norm = (c.c_double * count)(*([-1] * count)) if want_norm else None
    ll = c.c_longlong

    def batch_args(a_ptr, s_ptr, u_ptr, v_ptr):
        args = [h, job, rank, m, n, a_ptr, lda, ll(sa), s_ptr, ll(ss)]
        args.extend([u_ptr, ldu, ll(su), v_ptr, ldv, ll(sv)])
        return args

    query_args = batch_args(None, None, None, None)
    size = query(getattr(lib, name + "_bufferSize"), *query_args, tail=(count,))
    width = np.dtype(dtype).itemsize // 4
    slot = (m + n) * n * width + n
    blocks = min(count, 32)
    if slot > 32768 and blocks > 1:
        slot = blocks * (((slot + 15) // 16 + 1) * 16)
    np.testing.assert_equal(size, (slot + count + width - 1) // width)
    if workspace == ["legacy"]:
        size = (m + n) * n + (n + count + width - 1) // width
    work = put(np.full(size + 1, -7, dtype))
    execute(lib, name, *batch_args(a, s, u, v), work, size, info, norm, count)
    np.testing.assert_equal(get(work)[-1], -7)
    np.testing.assert_array_equal(get(info), [0] * count + [-7])
    np.testing.assert_array_equal(get(a), x)
    spectra = get(s)
    np.testing.assert_array_equal(spectra[:, rank:], -7)

    check_batch(
        get, inputs, spectra, kind, rank, norm, (u, v, ldu, ldv) if job else None
    )


def check_batch(get, inputs, spectra, kind, rank, norm, vectors):
    count, n, m = inputs.shape
    job = vectors is not None
    if job:
        u, v, ldu, ldv = vectors

    def unpack(ptr, ld, rows):
        data = get(ptr)
        end = rank * ld
        np.testing.assert_array_equal(data[:, end:], -7)
        blocks = data[:, :end].reshape(count, rank, ld)
        np.testing.assert_array_equal(blocks[:, :, rows:], -7)
        return blocks[:, :, :rows]

    if job:
        us, vs = unpack(u, ldu, m), unpack(v, ldv, n)
    for i in range(count):
        logging.info("batch %d", i)
        y = inputs[i].T
        left, values, right = np.linalg.svd(
            y.astype(np.complex128), full_matrices=False
        )
        t = spectra[i, :rank]
        if not (np.all(t >= 0) and np.all(t[:-1] >= t[1:])):
            pytest.fail(
                f"Batch {i}: expected nonnegative descending singular values, got {t}"
            )
        check(t, values[:rank], "sigma")
        if kind in ("tiny", "negative"):
            np.testing.assert_allclose(t, values[:rank], rtol=2e-5, atol=0)
        if norm is not None:
            if not (0 <= norm[i] <= 2e-05 * (np.linalg.norm(values) or 1)):
                pytest.fail(f"Batch {i}: residual norm {norm[i]} outside tolerance")
        if job:
            actual_u, actual_v = us[i].T, vs[i].T
            for z in (actual_u, actual_v):
                check(z.conj().T @ z, np.eye(rank), "orth")
            check(
                (actual_u * t) @ actual_v.conj().T,
                (left[:, :rank] * values[:rank]) @ right[:rank],
                "recon",
            )


@pytest.mark.parametrize("prefix", ["S", "C"], ids=["real_api", "complex_api"])
@pytest.mark.parametrize("side", [0, 1])
def test_l0_no_reflectors(runtime, buffers, prefix, side):
    lib, h = runtime
    put, get = buffers
    name = "aclsolverDn" + ("Sorgbr" if prefix == "S" else "Cungbr")
    dtype = np.float32 if prefix == "S" else np.complex64
    m, n = (5, 3) if side == 0 else (3, 5)
    data = put(np.full((n, m + 1), -7, dtype))
    info = put(np.array([53], np.int32))
    query(getattr(lib, name + "_bufferSize"), h, side, m, n, 0, None, m + 1, None)
    np.testing.assert_equal(
        getattr(lib, name)(h, side, m, n, 0, data, m + 1, None, None, 0, info), 0
    )
    np.testing.assert_equal(get(info)[0], 0)
    out = get(data)
    np.testing.assert_array_equal(out[:, :m].T, np.eye(m, n))
    np.testing.assert_array_equal(out[:, m], -7)


def contract_args(h, prefix, op, fault, data):
    a, d, e, q, p = data
    name = "aclsolverDn" + prefix
    missing = fault == "missing_output"
    tail = []
    if op == "gebrd":
        name += "gebrd"
        qargs = [h, 4, 2]
        args = qargs + [a, 4, None if missing else d, e, q, p]
    elif op == "generate":
        name += "orgbr" if prefix == "S" else "ungbr"
        args = qargs = [h, 0, 4, 2, 2, None if missing else a, 4, q]
    else:
        name += "gesvdaStridedBatched"
        ll = c.c_longlong
        args = qargs = [
            h,
            1,
            2,
            4,
            2,
            a,
            4,
            ll(8),
            d,
            ll(2),
            q,
            4,
            ll(8),
            None if missing else p,
            2,
            ll(4),
        ]
        tail = [1]
    return name, args, qargs, tail


@pytest.mark.parametrize("prefix", ["S", "C"], ids=["real_api", "complex_api"])
@pytest.mark.parametrize("op", ["gebrd", "generate", "svd"])
@pytest.mark.parametrize(
    "fault", ["device_size", "missing_output", "negative_workspace", "missing_info"]
)
def test_l2_device_contract(runtime, buffers, prefix, op, fault):
    lib, h = runtime
    put, get = buffers
    dtype = np.float32 if prefix == "S" else np.complex64
    data = [put(np.full(16, -7, dtype)) for _ in range(5)]
    info = put(np.array([53], np.int32))
    name, args, qargs, tail = contract_args(h, prefix, op, fault, data)
    work = None
    size = 0
    if op == "svd" and fault != "device_size":
        size = query(getattr(lib, name + "_bufferSize"), *qargs, tail=(1,))
        work = put(np.full(size, -7, dtype))
    if fault == "device_size":
        np.testing.assert_equal(
            getattr(lib, name + "_bufferSize")(*qargs, info, *tail), 3
        )
    else:
        size = -1 if fault == "negative_workspace" else size
        output = None if fault == "missing_info" else info
        np.testing.assert_equal(
            getattr(lib, name)(*args, work, size, output, *([None, 1] if tail else [])),
            3,
        )
    np.testing.assert_equal(get(info)[0], 53)
    for ptr in data:
        np.testing.assert_array_equal(get(ptr), -7)


@pytest.mark.parametrize("prefix", ["S", "C"], ids=["real_api", "complex_api"])
@pytest.mark.parametrize("fault", ["short", "alias", "misaligned", "info_overlap"])
def test_l2_workspace(runtime, buffers, prefix, fault):
    lib, h = runtime
    put, get = buffers
    dtype = np.float32 if prefix == "S" else np.complex64
    name = "aclsolverDn" + prefix + "gesvdaStridedBatched"
    ll = c.c_longlong
    a = put(np.full(8, -7, dtype))
    s = put(np.full(2, -7, np.float32))
    args = (h, 0, 2, 4, 2, a, 4, ll(8), s, ll(2), None, 1, ll(0), None, 1, ll(0))
    size = query(getattr(lib, name + "_bufferSize"), *args, tail=(1,))
    work = put(np.full(size + 1, -7, dtype))
    info = put(np.array([53], np.int32))
    target = work
    if fault == "short":
        size -= 1
    elif fault == "alias":
        args = (*args[:5], work, *args[6:])
    elif fault == "misaligned":
        target = c.c_void_p(work.value + 1)
    result = work if fault == "info_overlap" else info
    np.testing.assert_equal(getattr(lib, name)(*args, target, size, result, None, 1), 3)
    np.testing.assert_equal(get(info)[0], 53)
    for p in (a, s, work):
        np.testing.assert_array_equal(get(p), -7)


@pytest.mark.parametrize("prefix", ["S", "C"], ids=["real_api", "complex_api"])
@pytest.mark.parametrize("op", ["gebrd", "generate", "svd"])
@pytest.mark.parametrize("level", ["L0", "L1"])
def test_empty(runtime, buffers, prefix, op, level):
    lib, h = runtime
    put, get = buffers
    info = put(np.array([53, -7], np.int32))
    name = "aclsolverDn" + prefix
    if op == "gebrd":
        name += "gebrd"
        m, n = (0, 4) if level == "L0" else (4, 0)
        query(getattr(lib, name + "_bufferSize"), h, m, n)
        args = [h, m, n, None, max(1, m), None, None, None, None]
    elif op == "generate":
        name += "orgbr" if prefix == "S" else "ungbr"
        side, m, n = (0, 4, 0) if level == "L0" else (1, 0, 4)
        args = [h, side, m, n, 0, None, max(1, m), None]
        query(getattr(lib, name + "_bufferSize"), *args)
    else:
        name += "gesvdaStridedBatched"
        ll = c.c_longlong
        args = [
            h,
            int(level == "L1"),
            1,
            4,
            1,
            None,
            4,
            ll(4),
            None,
            ll(1),
            None,
            4,
            ll(4),
            None,
            1,
            ll(1),
        ]
        np.testing.assert_equal(
            query(getattr(lib, name + "_bufferSize"), *args, tail=(0,)), 0
        )
    np.testing.assert_equal(
        getattr(lib, name)(*args, None, 0, info, *([None, 0] if op == "svd" else [])), 0
    )
    np.testing.assert_array_equal(get(info), [53 if op == "svd" else 0, -7])
