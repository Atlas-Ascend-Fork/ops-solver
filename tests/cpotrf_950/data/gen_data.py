# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Standard build.sh data hook for the Ascend950 cpotrf C API."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "utils/cholesky"))
from fixtures import generate  # noqa: E402

if __name__ == "__main__":
    if Path(sys.argv[0]).resolve() == Path(__file__).resolve():
        parser = argparse.ArgumentParser(description="Generate cpotrf fixture data.")
        parser.parse_args()
    generate(Path(__file__).resolve().parent, "cpotrf")
