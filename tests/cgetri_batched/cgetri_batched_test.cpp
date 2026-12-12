/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <stdexcept>
#include <string>

#include "../utils/complex_solver_test.h"

namespace
{
int ParseIntArg(const char* value, const char* name)
{
    const std::string text(value);
    std::size_t consumed = 0;
    const int parsed = std::stoi(text, &consumed);
    if (consumed != text.size())
    {
        throw std::invalid_argument(std::string("invalid integer argument for ") + name + ": " + text);
    }
    return parsed;
}
}  // namespace

int main(int argc, char** argv)
{
    using namespace ComplexSolverTest;
    try
    {
        int device = argc > 1 ? ParseIntArg(argv[1], "device") : 0;
        int m = argc > 2 ? ParseIntArg(argv[2], "m") : 48;
        int n = m;
        int batch = argc > 3 ? ParseIntArg(argv[3], "batch") : 2;
        Require(m > 0 && n > 0 && batch > 0, "positive dimensions required");
        Session session(device);
        RunBatched(session, false, n, batch, "cgetri_batched");
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << std::endl;
        return 1;
    }
}
