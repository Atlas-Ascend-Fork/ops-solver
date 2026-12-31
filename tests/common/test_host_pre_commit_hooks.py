# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""精简后的 .pre-commit-config.yaml 约定守卫（issue #1545）。

pre-commit 仅保留代码提交质量与开源合规钩子；Host 测试回归由 CI 的 HostUT 门禁
全量运行（scripts/ci/run_host_ut.sh），算子功能与精度回归由 PreSmoke 门禁增量运行
（scripts/ci/run_smoke.sh + scripts/ci/select_ops.py）。本文件固化七条约定：

1. 测试钩子不得回流 .pre-commit-config.yaml（#762/#909 的教训：钩子注册表越大越易
   腐化，且与 HostUT/PreSmoke 门禁完全重复）；
2. tests/README.md 登记行完整，全部 Host 测试归属 HostUT 门禁，且英文镜像
   tests/README_en.md 的登记面与中文权威表双向一致；
3. 原钩子锚定的算子功能/精度判定资产在 select_ops.py 规则下必然触发对应算子或全量
   冒烟，判定资产改动不会静默失去冒烟覆盖；
4. OAT.xml 中理由含 PACO 的路径级豁免必须仍然成立：被豁免路径下仍须有文件携带
   PACO/GPL 署名（防止实现整体重写后豁免腐化、目录静默脱离合规扫描）；
5. OAT.xml 中全部路径级（filepath）豁免必须仍然匹配至少一个在库文件（防止目标
   目录移动/改名/删除后豁免静默失效，产生合规扫描盲点或误报）；
6. tests/utils/README.md 与 README_en.md 的工具表必须登记目录内全部深度 1 共享
   工具（防止中英双语清单与目录现实漂移，读者漏检在用工具及其消费方）；
7. tests/<op>/README.md 与 README_en.md 的目录树必须登记目录内全部深度 1 的
   真实文件与子目录（防止 ut/ Host 回归守卫、适配头等测试资产新增后对读者
   不可见）；assets/data/ 等嵌套路径允许预登记，按首段路径分量匹配；
   ```text 与裸 ``` 两种围栏的目录树均参与核验。
"""

import importlib.util
import os
import re
import shutil
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / ".pre-commit-config.yaml"
README = ROOT / "tests" / "README.md"
README_EN = ROOT / "tests" / "README_en.md"
PREPARE_MAKESELF = ROOT / "scripts" / "ci" / "prepare_makeself.sh"
FETCH_CMAKE = ROOT / "cmake" / "third_party" / "makeself-fetch.cmake"
OAT_CONFIG = ROOT / "OAT.xml"
UTILS_DIR = ROOT / "tests" / "utils"

# 精简后必须保留的质量与开源合规钩子（缺一即红，防止误删合规门禁）。
REQUIRED_HOOK_IDS = (
    "trailing-whitespace",
    "end-of-file-fixer",
    "check-yaml",
    "check-added-large-files",
    "check-merge-conflict",
    "detect-private-key",
    "check-json",
    "clang-format",
    "ruff-check",
    "ruff-format",
    "typos",
    "oat-check",
)


def _hooks():
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    return [hook for repo in config.get("repos", []) for hook in repo.get("hooks", [])]


def _readme_rows(readme=README):
    rows = {}
    for line in readme.read_text(encoding="utf-8").splitlines():
        match = re.match(r"^\| (tests/[\w/]+/test_host_\w+\.py) \|(.*)\|$", line)
        if match:
            rows[match.group(1)] = match.group(2)
    return rows


def _host_tests():
    return sorted(
        path.relative_to(ROOT).as_posix()
        for path in (ROOT / "tests").rglob("test_host_*.py")
    )


def _selector():
    spec = importlib.util.spec_from_file_location(
        "select_ops_guard", ROOT / "scripts/ci/select_ops.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_config_keeps_quality_and_compliance_hooks():
    ids = [hook["id"] for hook in _hooks()]
    missing = [name for name in REQUIRED_HOOK_IDS if name not in ids]
    duplicated = sorted({name for name in ids if ids.count(name) > 1})
    assert not missing, f".pre-commit-config.yaml 缺少质量/合规钩子：{missing}"
    assert not duplicated, f".pre-commit-config.yaml 钩子 id 重复：{duplicated}"


def test_config_has_no_test_hooks():
    # 约定：pre-commit 不承载任何测试。测试钩子回流会让 PreBuild 阶段重复执行
    # HostUT/PreSmoke 已覆盖的回归（含提交期编译 C++ TU 的精度裁决套件）。
    offenders = []
    for hook in _hooks():
        if "pytest" in hook.get("entry", ""):
            offenders.append((hook["id"], "entry 运行 pytest"))
        if hook["id"].endswith("-tests") or hook["id"].endswith("-test"):
            offenders.append((hook["id"], "hook id 为测试钩子命名"))
    config_text = CONFIG.read_text(encoding="utf-8")
    assert "- repo: local" not in config_text, (
        ".pre-commit-config.yaml 不得再挂 local 仓库段"
    )
    assert not offenders, f"测试钩子回流 .pre-commit-config.yaml：{offenders}"


def test_every_host_test_has_readme_row():
    rows = _readme_rows()
    missing = [name for name in _host_tests() if name not in rows]
    assert not missing, f"tests/README.md 缺少登记行：{missing}"


def test_readme_rows_belong_to_host_ut_gate():
    # 登记表第 3 列为运行门禁：全部 Host 测试由 HostUT 全量运行，不再登记 pre-commit
    # 钩子（钩子已随 #1545 精简，登记回 hook id 会误导贡献者以为提交期仍执行测试）。
    rows = _readme_rows()
    offenders = [
        (name, text) for name, text in rows.items() if "| HostUT |" not in text
    ]
    assert not offenders, f"登记行的运行门禁列未标注 HostUT：{offenders}"
    for readme in (README, README_EN):
        assert "pre-commit run" not in readme.read_text(encoding="utf-8"), (
            f"{readme.name} 不再提供 pre-commit 单钩子运行示例（测试钩子已精简）"
        )


def test_en_readme_rows_match_chinese_mirror():
    # 英文镜像曾只追平格式、未追平登记行（一度缺 33 行）：新增测试只登记中文侧
    # 会让英文读者漏检整套回归。此守卫把英文登记面钉在中文权威表上，双向漂移即红。
    zh = _readme_rows()
    en = _readme_rows(README_EN)
    missing = sorted(set(zh) - set(en))
    extra = sorted(set(en) - set(zh))
    assert not missing and not extra, (
        "tests/README_en.md 登记行与 tests/README.md 不一致："
        f"英文缺失={missing}，英文多出={extra}"
    )


def test_en_readme_registers_every_host_test():
    en = _readme_rows(README_EN)
    missing = []
    for name in _host_tests():
        if name not in en:
            missing.append(name)
    assert not missing, f"tests/README_en.md 缺少登记行：{missing}"


def test_en_readme_registered_rows_exist():
    en = _readme_rows(README_EN)
    stale = []
    for name in en:
        if not (ROOT / name).is_file():
            stale.append(name)
    assert not stale, f"tests/README_en.md 登记了不存在的测试文件：{stale}"


def test_en_readme_rows_belong_to_host_ut_gate():
    en = _readme_rows(README_EN)
    offenders = []
    for name, text in en.items():
        if "| HostUT |" not in text:
            offenders.append(name)
    assert not offenders, (
        f"tests/README_en.md 登记行的运行门禁列未标注 HostUT：{offenders}"
    )


UTILS_TOOLS_SUFFIXES = (".py", ".h", ".cpp")


def _shared_utils():
    """tests/utils 深度 1 的共享工具文件（排除 Host 测试自身与 README）。"""
    names = []
    for path in UTILS_DIR.iterdir():
        if not path.is_file():
            continue
        if path.suffix not in UTILS_TOOLS_SUFFIXES:
            continue
        if path.name.startswith("test_host_") or path.name.startswith("README"):
            continue
        names.append(path.name)
    return sorted(names)


def _readme_tool_names(readme):
    """README 工具表首列登记的文件名（cholesky/ 等子路径形态取 basename）。"""
    names = set()
    for line in readme.read_text(encoding="utf-8").splitlines():
        match = re.match(r"^\|\s*([\w./]+?\.(?:py|h|cpp))\s*\|", line)
        if match:
            names.add(Path(match.group(1)).name)
    return names


def test_utils_readmes_register_every_shared_tool():
    """tests/utils/README.md 与 README_en.md 的工具表须登记全部深度 1 共享工具。

    工具表是中英双语读者发现共享工具及其消费方的唯一清单；清单漂移意味着
    在用工具（及其全部消费方）对读者不可见。本守卫把清单钉在目录现实上：
    新增深度 1 共享工具必须同时登记中英两表，否则 HostUT 即时变红。
    """
    tools = _shared_utils()
    offenders = []
    for readme in (UTILS_DIR / "README.md", UTILS_DIR / "README_en.md"):
        listed = _readme_tool_names(readme)
        missing = []
        for name in tools:
            if name not in listed:
                missing.append(name)
        if missing:
            offenders.append(f"{readme.name} 未登记 {missing}")
    assert not offenders, (
        "tests/utils 工具清单与目录现实不一致（补登记行或清理目录）："
        + "; ".join(offenders)
    )


OP_README_NAMES = ("README.md", "README_en.md")
# utils/common 的清单面由约定 2/6 的登记守卫覆盖，不参与目录树核验。
OP_README_TREE_EXCLUDED_DIRS = ("utils", "common")


def _fence_blocks(text):
    """按行配对 ``` 围栏，产出语言标记为空或 text 的已闭合块内容。

    带语言标记的块（如 ```bash）整体跳过：其闭围栏行不会被误认为裸块
    的开围栏，避免带语言代码块在前时配对错位、目录树被静默跳过。
    """
    lines = text.splitlines()
    index, total = 0, len(lines)
    while index < total:
        opening = re.match(r"^```([^\s`]+)?[ \t]*$", lines[index])
        if opening is None:
            index += 1
            continue
        language = opening.group(1)
        end = index + 1
        while end < total and not re.match(r"^```[ \t]*$", lines[end]):
            end += 1
        if end >= total:
            return
        body = index + 1
        if language in (None, "text"):
            yield "\n".join(lines[body:end])
        index = end + 1


def _readme_tree_names(readme, root_name):
    """README 首个目录树块（```text 或裸 ``` 围栏）中深度 1 条目登记的名称；无树返回 None。

    根行若画成树行（├── <算子名>）即根目录自身，先行剔除；余下块内最小
    缩进前缀即深度 1（兼容根行顶格与根行带 │ 前缀两种树写法），子级行
    不参与、避免叶名与深度 1 同名造成漏报；嵌套路径条目（如
    assets/data/）取首段路径分量，与「树允许预登记运行时生成目录」的
    约定保持一致。
    """
    text = readme.read_text(encoding="utf-8")
    for block in _fence_blocks(text):
        if "──" not in block:
            continue
        rows = []
        for line in block.splitlines():
            match = re.match(r"([\s│]*)([├└]──)\s*(\S+)", line)
            if not match:
                continue
            token = match.group(3).split("#")[0].split("//")[0]
            token = token.rstrip("/").split("/")[0]
            if token == root_name:
                continue
            rows.append((len(match.group(1)), token))
        if not rows:
            return set()
        shallowest = min(prefix for prefix, _ in rows)
        names = set()
        for prefix, token in rows:
            if prefix != shallowest:
                continue
            if token.startswith(("$", "{")) or "..." in token:
                continue
            names.add(token)
        return names
    return None


def _write_lines(path, *lines):
    """把若干行写入文件（每行以换行结束），返回该路径。"""
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_readme_tree_names_depth1_contract(tmp_path):
    """深度 1 契约：注释剥离、嵌套路径取首段、子级行不进登记集合、占位条目剔除。"""
    readme = _write_lines(
        tmp_path / "README.md",
        "```text",
        "op/",
        "├── a.cpp  # 注释",
        "├── assets/data/  # runner 生成",
        "├── st/",
        "│   └── cases.json",
        "├── ...",
        "└── ut/  # 守卫",
        "```",
    )
    assert _readme_tree_names(readme, "op") == {"a.cpp", "assets", "st", "ut"}


def test_readme_tree_names_root_drawn_as_tree_row(tmp_path):
    """根行画成树行（├── <算子名>）即根目录自身：先剔除，余下最小缩进为深度 1。"""
    rooted = _write_lines(
        tmp_path / "README_b.md",
        "```text",
        "├── op",
        "│   ├── a.cpp  // 注释",
        "│   ├── st",
        "│   │   └── cases.json",
        "│   └── assets/data/",
        "```",
    )
    assert _readme_tree_names(rooted, "op") == {"a.cpp", "st", "assets"}


def test_readme_tree_names_bare_fence(tmp_path):
    """裸 ``` 围栏里的目录树同样参与核验。"""
    bare = _write_lines(
        tmp_path / "README_bare.md",
        "```",
        "op2/",
        "├── a.cpp",
        "└── ut/",
        "```",
    )
    assert _readme_tree_names(bare, "op2") == {"a.cpp", "ut"}


def test_readme_tree_names_after_language_fence(tmp_path):
    """树之前有带语言标记的代码块时，围栏配对不错位、目录树不被跳过。"""
    lang_lead = _write_lines(
        tmp_path / "README_lang_lead.md",
        "## 编译运行",
        "",
        "```bash",
        "python3 run.py",
        "```",
        "",
        "## 目录结构介绍",
        "",
        "```",
        "op3/",
        "├── a.cpp",
        "└── ut/",
        "```",
    )
    assert _readme_tree_names(lang_lead, "op3") == {"a.cpp", "ut"}


def test_readme_tree_names_absent_returns_none(tmp_path):
    """无目录树返回 None。"""
    plain = _write_lines(tmp_path / "plain.md", "无目录树")
    assert _readme_tree_names(plain, "op") is None


def _op_tree_unregistered(op_dir, readme):
    """readme 目录树缺登的深度 1 真实条目清单；README 无目录树返回 None。"""
    listed = _readme_tree_names(readme, op_dir.name)
    if listed is None:
        return None
    unregistered = []
    for entry in sorted(op_dir.iterdir()):
        if entry.name == "__pycache__" or entry.name.startswith("README"):
            continue
        if entry.name not in listed:
            unregistered.append(entry.name)
    return unregistered


def test_op_readme_trees_match_directory_reality():
    """tests/<op>/README*.md 的目录树须登记目录内全部深度 1 真实条目。

    目录树是读者了解测试工程构成的唯一导航；树与目录现实漂移意味着新增的
    Host 回归守卫（ut/）、适配头等测试资产对读者不可见。本守卫把树钉在目录
    现实上：新增深度 1 条目须同步登记中英两树，否则 HostUT 即时变红。
    README 镜像自身与 __pycache__ 不参与核验；assets/data/ 等运行时生成
    目录允许预登记（按首段路径分量匹配），只做「目录现实 → 树」单向核验。
    """
    offenders = []
    for op_dir in sorted((ROOT / "tests").iterdir()):
        if not op_dir.is_dir() or op_dir.name in OP_README_TREE_EXCLUDED_DIRS:
            continue
        for readme_name in OP_README_NAMES:
            readme = op_dir / readme_name
            if not readme.exists():
                continue
            missing = _op_tree_unregistered(op_dir, readme)
            if missing:
                rel = readme.relative_to(ROOT).as_posix()
                offenders.append(f"{rel} 树未登记 {missing}")
    assert not offenders, (
        "算子测试 README 目录树与目录现实不一致（补登记行或清理目录）："
        + "; ".join(offenders)
    )


def test_readme_full_run_covers_non_test_host_suites():
    # 全量命令若按 test_host_*.py 过滤，会漏掉同样纯 Host、不按该命名约定的校验套件；
    # 唯一需要 torch_npu 设备环境的 pytest 套件必须显式排除，不能靠文件名过滤顺带排除。
    commands = [
        line
        for line in README.read_text(encoding="utf-8").splitlines()
        if line.startswith("env -u LD_LIBRARY_PATH python3 -m pytest")
    ]
    assert len(commands) == 1, f"README 应恰有一条全量命令，实际：{commands}"
    command = commands[0]
    assert "python_files=" not in command, (
        "README 全量命令不得按 python_files 过滤，否则会漏跑非 test_host_*.py 的 Host 套件："
        + command
    )
    assert "--ignore=tests/cholesky/test_runtime_failures.py" in command, (
        "README 全量命令须显式排除唯一需要 torch_npu 的 pytest 套件：" + command
    )


def test_readme_en_full_run_command_matches_zh_constraints():
    # en 镜像的全量命令须满足与 zh 相同的三条约束；只钉一侧会放走另一侧的漂移。
    commands = []
    for line in README_EN.read_text(encoding="utf-8").splitlines():
        if line.startswith("env -u LD_LIBRARY_PATH python3 -m pytest"):
            commands.append(line)
    assert len(commands) == 1, f"README_en.md 应恰有一条全量命令，实际：{commands}"
    command = commands[0]
    assert "python_files=" not in command, (
        "README_en.md 全量命令不得按 python_files 过滤：" + command
    )
    assert "--ignore=tests/cholesky/test_runtime_failures.py" in command, (
        "README_en.md 全量命令须显式排除依赖 torch_npu 的套件：" + command
    )


def test_makeself_pin_matches_fetch_cmake():
    """prepare_makeself.sh 内嵌的 makeself URL/SHA256 须与 cmake 定义一致（#785 迁移）。

    原 cpack 钩子 entry 内嵌同源下载逻辑并由此守卫对齐；钩子随 #1545 精简后，
    makeself 的统一供给点是 scripts/ci/prepare_makeself.sh（HostUT 前置步骤）。
    """
    fetch = FETCH_CMAKE.read_text(encoding="utf-8")
    url = re.search(r'set\(MAKESELF_URL "([^"]+)"\)', fetch)
    digest = re.search(r"URL_HASH SHA256=([0-9a-f]{64})", fetch)
    assert url and digest, "makeself-fetch.cmake 缺少 URL / URL_HASH"
    script = PREPARE_MAKESELF.read_text(encoding="utf-8")
    script_url = re.search(r"^URL=(\S+)$", script, re.M)
    script_digest = re.search(r"^SHA256=([0-9a-f]{64})$", script, re.M)
    assert script_url and script_digest, "prepare_makeself.sh 缺少 URL / SHA256 定义"
    assert script_url.group(1) == url.group(1), (
        "prepare_makeself.sh 的 makeself URL 与 makeself-fetch.cmake 不一致"
    )
    assert script_digest.group(1) == digest.group(1), (
        "prepare_makeself.sh 的 makeself SHA256 与 makeself-fetch.cmake 不一致"
    )


# prepare_makeself.sh 缓存守卫（!1425/#1523）的四态判据：空目录、只剩单个标记、
# 仅剩预期归档（mv 后 tar 前的合法中间态）都放行到下载阶段；非空且无任何标记/
# 归档的目录是污染目标，必须拒绝。下载用 PATH 桩拦截：只记录被调用、不真正下载，
# 因此整个判据矩阵可离线确定性复跑。
MAKESELF_STUB_EXIT = 97


# 执行prepare_makeself.sh的逐字节临时副本：仓内原文件无可执行位，直接跑需经解释器
# 字面量；副本经自身shebang（#!/bin/bash）由内核加载，命令行只含副本的绝对路径，
# 守卫判据逻辑与原文件完全一致。
def _makeself_state_run(tmp_path, name, populate):
    """按给定形态准备缓存目录并运行 prepare_makeself.sh，返回 (cache, marker, run)。"""
    cache = tmp_path / name / "cache"
    cache.mkdir(parents=True)
    populate(cache)
    bin_dir = tmp_path / name / "bin"
    bin_dir.mkdir()
    script = tmp_path / name / "prepare_makeself.sh"
    script.write_bytes(PREPARE_MAKESELF.read_bytes())
    script.chmod(0o755)
    marker = tmp_path / name / "curl_called"
    stub = bin_dir / "curl"
    stub.write_text(
        f'#!/bin/sh\ntouch "{marker}"\nexit {MAKESELF_STUB_EXIT}\n', encoding="utf-8"
    )
    stub.chmod(0o755)
    env = dict(os.environ)
    env["PATH"] = str(bin_dir) + os.pathsep + env.get("PATH", "")
    env["SOLVER_MAKESELF_CACHE"] = str(cache)
    run = subprocess.run(
        [str(script)],
        capture_output=True,
        text=True,
        timeout=60,
        env=env,
    )
    return cache, marker, run


def test_prepare_makeself_cache_guard_state_matrix(tmp_path):
    """缓存四态守卫：杂物目录拒绝且内容原样保留；空/单标记/仅剩归档放行到下载。"""
    cache, marker, run = _makeself_state_run(tmp_path, "empty", lambda c: None)
    assert "is not a makeself cache" not in run.stderr, run.stderr
    assert marker.exists(), "空目录应放行到下载阶段"

    def junk(c):
        (c / "important.txt").write_text("keep", encoding="utf-8")

    cache, marker, run = _makeself_state_run(tmp_path, "junk", junk)
    assert run.returncode == 1, run.stdout + run.stderr
    assert "is not a makeself cache" in run.stderr, run.stderr
    assert sorted(p.name for p in cache.iterdir()) == ["important.txt"]
    assert not marker.exists(), "被拒绝的目录不应触发下载"

    def partial(c):
        (c / "makeself.sh").write_text("#!/bin/sh\n", encoding="utf-8")

    cache, marker, run = _makeself_state_run(tmp_path, "partial", partial)
    assert "is not a makeself cache" not in run.stderr, run.stderr
    assert marker.exists(), "含单标记的部分缓存应放行（重新下载自愈）"

    def archive_only(c):
        (c / "makeself-release-2.5.0-patch1.tar.gz").write_bytes(b"not a real archive")

    cache, marker, run = _makeself_state_run(tmp_path, "archive_only", archive_only)
    assert "is not a makeself cache" not in run.stderr, run.stderr
    assert marker.exists(), (
        "仅剩预期归档的中间态必须放行（#1523 否则会每轮退出 1 死锁）"
    )


# PACO 署名标记：许可证标识、项目名、版权人域名/姓名，与 OAT.xml 豁免理由口径一致。
PACO_ATTRIBUTION = re.compile(r"GPL-3\.0|PACO|fudan\.edu\.cn|Shina Guo|Yuan Tang")


def _paco_exemption_prefixes():
    """OAT.xml 中理由含 PACO 的路径级豁免所登记的路径前缀（去掉 /.* 后缀）。"""
    config = ET.parse(OAT_CONFIG).getroot()
    prefixes = []
    for item in config.iter("filteritem"):
        if item.get("type") != "filepath":
            continue
        name = item.get("name", "")
        if "PACO" not in item.get("desc", "") or not name.endswith("/.*"):
            continue
        prefixes.append(name[: -len("/.*")])
    return prefixes


def test_paco_exemptions_still_match_file_reality():
    """OAT.xml 的 PACO 路径豁免必须仍然成立：被豁免路径下至少一个文件含 PACO 署名。

    sgeqrf 教训：豁免随 PACO 引入登记，实现被整体重写后理由（"keeps its
    GPL-3.0-or-later dual license header"）失实而无机制暴露，整个目录静默脱离
    许可/版权扫描。只要 PACO 豁免还在，其路径下就必须仍有署名文件；失实时
    要么恢复署名并登记 THIRD_PARTY，要么移除豁免。
    """
    stale = []
    for prefix in _paco_exemption_prefixes():
        base = ROOT / prefix
        if not base.is_dir():
            stale.append(f"{prefix}: 豁免路径不存在，请清理 OAT.xml 条目")
            continue
        found = False
        for path in sorted(base.rglob("*")):
            if not path.is_file():
                continue
            try:
                text = path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            if PACO_ATTRIBUTION.search(text):
                found = True
                break
        if not found:
            stale.append(f"{prefix}: 无任何文件含 PACO/GPL 署名，豁免前提已失实")
    assert not stale, (
        "OAT.xml 的 PACO 豁免已失实（恢复作者署名并登记 THIRD_PARTY，或移除豁免）："
        + "; ".join(stale)
    )


THIRD_PARTY_DOCS = (
    ROOT / "docs" / "THIRD_PARTY.md",
    ROOT / "docs" / "THIRD_PARTY_en.md",
)


def _registry_base_dir(token, doc_name, problems):
    """目录语境 token：返回去掉尾斜杠的目录名；目录不存在时记入问题列表。"""
    base = token.rstrip("/")
    if not (ROOT / base).is_dir():
        problems.append(f"{doc_name}: 登记目录 {token} 不存在")
    return base


def _registry_glob_files(base, token, doc_name, problems):
    """通配 token 相对目录语境展开 → 排序后的仓内相对路径列表；无匹配记问题。"""
    pattern = f"{base}/{token}" if base else token
    matched = []
    for path in ROOT.glob(pattern):
        matched.append(str(path.relative_to(ROOT)))
    if not matched:
        problems.append(f"{doc_name}: 登记通配 {token} 无匹配文件")
    matched.sort()
    return matched


def _registry_plain_files(candidate, token, doc_name, problems):
    """精确文件 token：文件存在返回单元素集合，否则记问题并返回空集合。"""
    if (ROOT / candidate).is_file():
        return {candidate}
    problems.append(f"{doc_name}: 登记文件 {token} 不存在")
    return set()


def _registry_row_files(tokens, doc_name, problems):
    """按序解析一行登记的 token → 该行指向的文件集合。

    以 / 结尾的 token 建立目录语境（_registry_base_dir），含 * 的 token 按语境
    展开 glob（_registry_glob_files），其余按语境解析为精确文件
    （_registry_plain_files）；细则下沉 helper，本函数块嵌套保持两层。
    """
    files = set()
    base = ""
    for token in tokens:
        if token.endswith("/"):
            base = _registry_base_dir(token, doc_name, problems)
            continue
        if "*" in token:
            files.update(_registry_glob_files(base, token, doc_name, problems))
        else:
            candidate = f"{base}/{token}" if base else token
            files.update(_registry_plain_files(candidate, token, doc_name, problems))
    return files


def _registry_doc_files(doc, problems):
    """解析单份 THIRD_PARTY 文档的组件表「仓库内路径」列 → 该文档指向的文件集合。

    单元格内 token 以反引号成对；解析不出反引号 token 的行跳过；整表解析不出
    任何组件行时直接报问题，防止表格结构变化后守卫静默失效。
    """
    files = set()
    rows = 0
    for line in doc.read_text(encoding="utf-8").splitlines():
        if not line.startswith("|"):
            continue
        cells = line.split("|")
        if len(cells) < 3:
            continue
        tokens = re.findall(r"`([^`]+)`", cells[2])
        if not tokens:
            continue
        rows += 1
        files.update(_registry_row_files(tokens, doc.name, problems))
    if rows == 0:
        problems.append(f"{doc.name}: 清单表未解析出任何组件行（表格结构可能已变化）")
    return files


def _third_party_registry():
    """解析 THIRD_PARTY 组件清单表的「仓库内路径」列 → (解析出的文件集合, 登记问题列表)。"""
    files = set()
    problems = []
    for doc in THIRD_PARTY_DOCS:
        if not doc.is_file():
            problems.append(f"{doc.name}: 清单文档不存在")
            continue
        files.update(_registry_doc_files(doc, problems))
    return files, problems


def test_third_party_registry_matches_file_reality():
    """THIRD_PARTY 组件清单登记的文本形态文件必须存在且携带 PACO/GPL 署名。

    维护约定（docs/THIRD_PARTY.md）：「触碰上表所列文件时保留其原始 PACO 双许可
    文件头，不得替换为 CANN OSL 头」。9621d6d 声明式冒烟迁移的教训：带 PACO 署名
    的 data/gen_data.py 与 data/verify_result.py 被删除，改写出的 st/golden.py 却
    配了 CANN OSL 头，而清单表仍将其登记为 GPL-3.0-or-later 成分——前缀级
    「至少一个署名文件」守卫（上一条）无法发现这种单文件换头。本条把清单收敛到
    文件粒度：登记路径必须存在；文本形态的登记文件必须含 PACO 署名；.json 无法
    携带头注释，豁免署名检查（存在性仍校验）。
    """
    files, problems = _third_party_registry()
    for name in sorted(files):
        if name.endswith(".json"):
            continue
        text = (ROOT / name).read_text(encoding="utf-8", errors="ignore")
        if not PACO_ATTRIBUTION.search(text):
            problems.append(f"{name}: 已登记为第三方成分但无 PACO/GPL 署名头")
    assert not problems, (
        "THIRD_PARTY 组件清单与文件现实失配（按维护约定保留原始 PACO 双许可头，"
        "或同步更新清单与 OAT 豁免理由）：" + "; ".join(problems)
    )


def _filepath_exemptions():
    """OAT.xml 中全部路径级（filepath）豁免登记的正则原文。"""
    config = ET.parse(OAT_CONFIG).getroot()
    names = []
    for item in config.iter("filteritem"):
        if item.get("type") == "filepath" and item.get("name"):
            names.append(item.get("name"))
    return names


def _tracked_repo_files():
    out = subprocess.run(
        [shutil.which("git"), "-C", str(ROOT), "ls-files"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return out.splitlines()


def test_every_filepath_exemption_still_matches_a_file():
    """OAT.xml 的每条路径级豁免必须仍然匹配至少一个在库文件。

    sgeqrf 教训（#1568）的推广：豁免随引入登记后，目标会被移动、改名或整体
    重写。PACO 理由的豁免由上一条约定做署名核验；本条覆盖全部 filepath 豁免
    ——包括已历两次目录迁移、靠人工同步路径的 solver_adapter.h 精确登记，与
    data 用例表一类正则登记——目标失配即死条目，会让合规扫描产生盲点或误报，
    必须在 HostUT 即时变红。
    """
    files = _tracked_repo_files()
    stale = []
    for pattern in _filepath_exemptions():
        try:
            matcher = re.compile(pattern)
        except re.error:
            stale.append(f"{pattern}: 正则非法")
            continue
        if not any(matcher.match(name) for name in files):
            stale.append(f"{pattern}: 无匹配文件，豁免已失效，请同步或清理 OAT.xml")
    assert not stale, (
        "OAT.xml 存在失效的路径级豁免（目标已移动/改名/删除）：" + "; ".join(stale)
    )


# 原 pre-commit 测试钩子锚定的判定/实现资产 → 预期 PreSmoke 选择结果（issue #1545）。
# selected_or_all：改动该文件必须触发对应算子冒烟或全量冒烟；none：纯文档改动明确跳过。
PRESMOKE_ANCHORS = (
    # 公共精度判据与冒烟框架（tests/common → 全量）
    ("tests/common/solver_smoke/compare.py", "selected_or_all"),
    ("tests/common/solver_smoke/runner.py", "selected_or_all"),
    ("tests/common/solver_smoke/generator.py", "selected_or_all"),
    ("tests/common/solver_smoke/cases.py", "selected_or_all"),
    # 共享测试工具（tests/utils → 全量）
    ("tests/utils/verify_utils.py", "selected_or_all"),
    ("tests/utils/lu_verify_utils.py", "selected_or_all"),
    ("tests/utils/getrf_verify_utils.py", "selected_or_all"),
    ("tests/utils/cholesky/fixtures.py", "selected_or_all"),
    # 共享实现（src/utils → 全量）
    ("src/utils/real_lu_common.h", "selected_or_all"),
    ("src/utils/host_common.h", "selected_or_all"),
    ("src/utils/aclsolver_scratch.cpp", "selected_or_all"),
    ("src/utils/aclsolver_auxiliary.cpp", "selected_or_all"),
    # 声明式套件判定资产（tests/<op>/st → 对应算子）
    ("tests/cgeqrf/st/cases.json", "selected_or_all"),
    ("tests/cgeqrf/st/golden.py", "selected_or_all"),
    ("tests/cheevj/st/cases.json", "selected_or_all"),
    ("tests/cheevj/st/golden.py", "selected_or_all"),
    ("tests/cgetrf/st/golden.py", "selected_or_all"),
    ("tests/sgetrs/st/cases.json", "selected_or_all"),
    ("tests/cgetrs/st/golden.py", "selected_or_all"),
    ("tests/sgetri/st/cases.json", "selected_or_all"),
    ("tests/cgetri_batched/st/cases.json", "selected_or_all"),
    ("tests/cmatinv_batched/st/golden.py", "selected_or_all"),
    # 存量 basic 套件数据脚本（tests/<op>/data → 对应算子）
    ("tests/sgetrf/data/verify_result.py", "selected_or_all"),
    ("tests/sgetrf/data/gen_data.py", "selected_or_all"),
    ("tests/cholesky/data/verify_result.py", "selected_or_all"),
    # 测试程序与实现源码（tests/<op>、src/<op> → 对应算子 + 消费者展开）
    ("tests/sgeqrf/sgeqrf_test.cpp", "selected_or_all"),
    ("tests/cheevj/cheevj_benchmark.cpp", "selected_or_all"),
    ("src/cgeqrf/arch35/cgeqrf_host.cpp", "selected_or_all"),
    ("src/cheevj/arch22/cheevj_host.cpp", "selected_or_all"),
    ("src/cpotrf/arch35/cholesky_device.h", "selected_or_all"),
    ("src/sgetri/sgetri_host.cpp", "selected_or_all"),
    # 构建系统与公共接口（→ 全量）
    ("build.sh", "selected_or_all"),
    ("CMakeLists.txt", "selected_or_all"),
    ("tests/CMakeLists.txt", "selected_or_all"),
    ("cmake/third_party/catlass-fetch.cmake", "selected_or_all"),
    ("include/cann_ops_solver_common.h", "selected_or_all"),
    # 仓库级脚本与依赖清单（未识别路径 fail-closed 回退全量）
    ("install_deps.sh", "selected_or_all"),
    ("requirements.txt", "selected_or_all"),
    ("scripts/package/install.sh", "selected_or_all"),
    ("scripts/util/gen_version_info.sh", "selected_or_all"),
    (".pre-commit-config.yaml", "selected_or_all"),
    ("tests/conftest.py", "selected_or_all"),
    # CI 自身（scripts/ci、.gitcode/workflows → 16x16 Spotrf 自检）
    ("scripts/ci/select_ops.py", "selected_or_all"),
    ("scripts/ci/run_smoke.sh", "selected_or_all"),
    ("scripts/ci/smoke_suite.sh", "selected_or_all"),
    (".gitcode/workflows/ut_action.yml", "selected_or_all"),
    (".gitcode/workflows/smoke_action.yml", "selected_or_all"),
    # 纯文档改动明确跳过设备冒烟
    ("docs/zh/cgeqrf.md", "none"),
    ("README.md", "none"),
)


def test_presmoke_anchors_trigger_selected_or_all_ops():
    """原钩子锚定的判定/实现资产在 select_ops.py 规则下不得静默失去冒烟覆盖。"""
    selector = _selector()
    available = selector.discover_ops(ROOT)
    assert available, "discover_ops 未发现任何算子测试目录"
    missed = []
    for path, expectation in PRESMOKE_ANCHORS:
        ops, reason = selector.select_ops([path], available)
        if expectation == "none":
            if ops or reason != "none":
                missed.append(f"{path} 预期跳过冒烟，实际 reason={reason} ops={ops}")
            continue
        if not ops:
            missed.append(f"{path} 未触发任何冒烟（reason={reason}）")
        elif reason not in ("all", "selected"):
            missed.append(f"{path} 触发 reason={reason}（期望 all/selected）")
    assert not missed, missed


def test_presmoke_ci_selftest_covers_selector_changes():
    # CI 选择器与冒烟脚本自身的改动由 16x16 Spotrf 自检样例回归（CI_SELFTEST_OP），
    # 这里固化该兜底不被静默移除。
    selector = _selector()
    available = selector.discover_ops(ROOT)
    assert "spotrf" in available, "CI 自检算子 spotrf 的测试目录缺失"
    ops, reason = selector.select_ops(["scripts/ci/select_ops.py"], available)
    assert ops == ["spotrf"] and reason == "selected", f"reason={reason} ops={ops}"


def test_removed_test_hook_companions_are_gone():
    # 随 cpack 钩子删除的缓存守卫测试不得残留（其守卫对象是钩子 entry 内嵌下载逻辑；
    # prepare_makeself.sh 的缓存加固由 #1523 跟进）。
    orphan = ROOT / "tests" / "common" / "test_host_cpack_hook_cache_guard.py"
    assert not orphan.exists(), (
        "test_host_cpack_hook_cache_guard.py 的守卫对象（cpack 钩子 entry）已随 #1545 删除，"
        "该测试文件应一并移除"
    )
