# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Resolve declared operand shapes against case parameters.

A shape entry is either a literal positive integer or the name of a scalar case
parameter (for example ``"n"``), mirroring how ops-blas CSV columns name matrix
dimensions. This keeps the declaration readable while letting one template cover
several orders.
"""

_MAX_ORDER = 8192


def resolve_dimension(value, case, owner, position):
    """Resolve one shape entry to a positive integer order."""
    if isinstance(value, bool):
        raise ValueError(
            f"{owner}: dimension {position} must be an integer, got {value!r}"
        )
    if isinstance(value, int):
        if not 1 <= value <= _MAX_ORDER:
            raise ValueError(
                f"{owner}: dimension {position} must be within 1..{_MAX_ORDER}, got {value}"
            )
        return value
    if isinstance(value, str):
        if value not in case:
            raise ValueError(
                f"{owner}: dimension {position} refers to unknown parameter {value!r}"
            )
        resolved = case[value]
        if isinstance(resolved, bool) or not isinstance(resolved, int):
            raise ValueError(
                f"{owner}: parameter {value!r} must be an integer, got {resolved!r}"
            )
        return resolve_dimension(resolved, case, owner, position)
    raise ValueError(
        f"{owner}: dimension {position} must be an integer or parameter name, got {value!r}"
    )


def operand_shape(operand, case):
    """Return ``(rows, columns)`` for a declared ``{"shape": [rows, cols]}`` operand."""
    shape = operand.get("shape")
    owner = operand.get("name", "operand")
    if not isinstance(shape, (list, tuple)) or len(shape) != 2:
        raise ValueError(f"{owner}: shape must be [rows, columns], got {shape!r}")
    return tuple(
        resolve_dimension(value, case, owner, index)
        for index, value in enumerate(shape)
    )
