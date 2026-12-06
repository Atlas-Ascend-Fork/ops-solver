# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""test/xlarft/xlarft_test.cpp 参数校验段同步目标的守卫。"""

import re
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[2] / "test" / "xlarft" / "xlarft_test.cpp"


def _function(name):
    """返回 name 对应函数的形参表与函数体（按花括号配对截取）。"""
    text = SOURCE.read_text(encoding="utf-8")
    match = re.search(r"\b" + name + r"\s*\(([^)]*)\)\s*\{", text)
    assert match, f"{SOURCE.name} 中找不到函数 {name}"
    depth = 1
    end = match.end()
    while depth:
        depth += {"{": 1, "}": -1}.get(text[end], 0)
        end += 1
    return match.group(1), text[match.end():end - 1]


def _stream_parameter(parameters):
    """形参表中 aclrtStream 形参的名字；没有则返回 None。"""
    match = re.search(r"aclrtStream\s+(\w+)", parameters)
    return match.group(1) if match else None


def test_workspace_pointer_checks_synchronize_handle_stream():
    """合法调用下发后同步的必须是 handle 绑定的 stream，而不是 nullptr（另一条流）。"""
    parameters, body = _function("CheckWorkspaceAndPointers")
    stream = _stream_parameter(parameters)
    assert stream, "CheckWorkspaceAndPointers 没有接收 handle 绑定的 stream"
    targets = re.findall(r"aclrtSynchronizeStream\(\s*([^)]*?)\s*\)", body)
    assert targets, "合法调用之后没有 aclrtSynchronizeStream"
    assert all(target == stream for target in targets), f"同步目标不是 handle 绑定的 stream：{targets}"


def test_run_bad_params_forwards_the_handle_stream():
    """RunBadParams 须把自己拿到的 stream 传给 CheckWorkspaceAndPointers，main 须传入绑定到 handle 的 stream。"""
    parameters, body = _function("RunBadParams")
    stream = _stream_parameter(parameters)
    assert stream, "RunBadParams 没有接收 handle 绑定的 stream"
    call = re.search(r"CheckWorkspaceAndPointers\(([^;]*?)\);", body, re.S)
    assert call, "RunBadParams 没有调用 CheckWorkspaceAndPointers"
    arguments = [argument.strip() for argument in call.group(1).split(",")]
    assert len(arguments) > 1 and arguments[1] == stream, (
        f"传给 CheckWorkspaceAndPointers 的第 2 个实参不是 {stream}：{arguments}"
    )
    _, main_body = _function("main")
    main_call = re.search(r"RunBadParams\(\s*handle\s*,\s*stream\s*\)", main_body)
    assert main_call, "main 没有把绑定到 handle 的 stream 传给 RunBadParams"
