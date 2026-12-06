# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""cpotrf 的 VectorBlocks 平台/核数守卫：非法平台或任务数不得返回非正的 block 数（#940）。"""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
# ---------------------------------------------------------------------------
# cpotrf 的 VectorBlocks 守卫（issue #940）：逐字抽取函数在 Host 编译执行。
# ---------------------------------------------------------------------------
DEVICE_HEADER = ROOT / "src" / "cpotrf" / "arch35" / "cholesky_device.h"

BLOCKS_PREAMBLE = r"""
#include <cstdint>
#include <cstdio>
#include <cstdlib>
namespace platform_ascendc {
struct PlatformAscendCManager {
    static PlatformAscendCManager* instance;
    static PlatformAscendCManager* GetInstance() { return instance; }
    unsigned GetCoreNumAiv() { return cores; }
    unsigned cores = 0;
};
PlatformAscendCManager* PlatformAscendCManager::instance = nullptr;
}
int VectorBlocks(int64_t tasks);
// argv[1]=平台单例是否存在（0/1），argv[2]=AIV core 数，argv[3]=task 数；RESULT <block 数>
int main(int argc, char** argv) {
    if (argc != 4) return 2;
    static platform_ascendc::PlatformAscendCManager platform;
    platform.cores = static_cast<unsigned>(std::atoi(argv[2]));
    platform_ascendc::PlatformAscendCManager::instance = std::atoi(argv[1]) ? &platform : nullptr;
    std::printf("RESULT %d\n", VectorBlocks(std::atoll(argv[3])));
    return 0;
}
"""

# (单例是否存在, AIV core 数, task 数, 期望 block 数)：非法的 core/task 数至少 1 个 block
BLOCK_CASES = (
    (0, 0, 64, 1),  # 平台单例未初始化：不得解引用空指针
    (1, 0, 64, 1),  # core 数非正：不得生成无效 blockDim
    (1, 8, 0, 1),  # task 数为 0
    (1, 8, -5, 1),  # task 数为负
    (1, 8, 3, 3),
    (1, 8, 64, 8),
)


@pytest.fixture(scope="module")
def vector_blocks_binary(tmp_path_factory):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("Host g++ is required to run the extracted VectorBlocks")
    header = DEVICE_HEADER.read_text(encoding="utf-8")
    start = header.index("int VectorBlocks(int64_t tasks)")
    end = header.index("\n}\n", start) + len("\n}\n")
    function = header[start:end]
    directory = tmp_path_factory.mktemp("cholesky_vector_blocks")
    source, binary = directory / "vector_blocks.cpp", directory / "vector_blocks"
    source.write_text(BLOCKS_PREAMBLE + function, encoding="utf-8")
    subprocess.run([compiler, "-std=c++17", str(source), "-o", str(binary)], check=True)
    return binary


@pytest.mark.parametrize("singleton,cores,tasks,expected", BLOCK_CASES)
def test_vector_blocks_never_returns_non_positive(
    vector_blocks_binary, singleton, cores, tasks, expected
):
    # 守卫被回退时：空单例用例段错误，core 数为 0 的用例返回 64 个 block
    command = [str(vector_blocks_binary), str(singleton), str(cores), str(tasks)]
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    assert completed.returncode == 0, "VectorBlocks crashed on an invalid platform"
    assert completed.stdout.split() == ["RESULT", str(expected)]
