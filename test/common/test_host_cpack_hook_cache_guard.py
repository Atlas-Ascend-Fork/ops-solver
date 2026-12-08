# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""cpack hook 的 makeself 缓存守卫（#910）：不覆盖非缓存目录，下载失败不改原状。"""

import hashlib
import os
import re
import shutil
import subprocess
import tarfile
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
HOOK_ID = "cpack-run-registration-tests"
# 桩 curl 记录自己被调用过，然后模拟下载失败；测试据此判断 hook 确实走到了下载步骤
CURL_STUB = '#!/bin/bash\necho called >> "$CURL_LOG"\nexit 7\n'


def hook_script():
    """Return the bash payload of the cpack hook entry (the argument of `bash -c`)."""
    raw = (ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8")
    config = yaml.safe_load(raw)
    hooks = []
    for repo in config["repos"]:
        hooks.extend(repo.get("hooks", []))
    entries = [hook["entry"] for hook in hooks if hook["id"] == HOOK_ID]
    if len(entries) != 1:
        pytest.fail(f"expected exactly one {HOOK_ID} hook, found {len(entries)}")
    match = re.match(r"^bash\s+-c\s+(['\"])(.*)\1$", entries[0], re.S)
    if match is None:
        pytest.fail(
            f"{HOOK_ID} entry is no longer a `bash -c '...'` payload: {entries[0][:80]!r}"
        )
    script = match.group(2)
    # 隔离前提：hook 必须从 SOLVER_MAKESELF_CACHE 取缓存目录，且只通过 PATH 中的 curl 下载；
    # 任一前提不成立时拒绝运行，避免测试碰到真实缓存目录或发起真实网络请求
    if "SOLVER_MAKESELF_CACHE" not in script:
        pytest.fail(
            f"{HOOK_ID} no longer reads SOLVER_MAKESELF_CACHE; refusing to touch the real cache"
        )
    if not re.search(r"(?:^|[;&|\s(])curl\s", script) or "wget" in script:
        pytest.fail(
            f"{HOOK_ID} no longer downloads with a bare `curl`; the PATH stub cannot isolate it"
        )
    return script


@pytest.fixture
def run_hook(tmp_path):
    """Run the hook payload with curl replaced by a recording, failing stub."""
    bash = shutil.which("bash")
    if bash is None:
        pytest.fail("bash is required to run the cpack hook payload")
    shims = tmp_path / "shims"
    shims.mkdir()
    curl = shims / "curl"
    curl.write_text(CURL_STUB, encoding="utf-8")
    curl.chmod(0o755)
    curl_log = tmp_path / "curl.log"
    script = hook_script()

    def run(cache, script=script, curl_stub=CURL_STUB):
        curl.write_text(curl_stub, encoding="utf-8")
        env = dict(os.environ, SOLVER_MAKESELF_CACHE=str(cache), CURL_LOG=str(curl_log))
        env["PATH"] = str(shims) + os.pathsep + env.get("PATH", "")
        return subprocess.run(
            [bash, "-c", script],
            cwd=str(tmp_path),
            env=env,
            capture_output=True,
            text=True,
        )

    run.curl_log = curl_log
    run.shims = shims
    return run


def test_refuses_to_replace_directory_that_is_not_a_cache(tmp_path, run_hook):
    cache = tmp_path / "cache"
    (cache / "important-project").mkdir(parents=True)
    keep = cache / "important-project" / "main.cpp"
    keep.write_text("int main() { return 0; }\n", encoding="utf-8")

    result = run_hook(cache)

    # 稳定副作用：非 0 退出、目录内容原样保留、未发起下载、未被改造成缓存目录
    assert result.returncode != 0
    assert keep.read_text(encoding="utf-8") == "int main() { return 0; }\n"
    assert sorted(p.name for p in cache.iterdir()) == ["important-project"]
    assert not run_hook.curl_log.exists()


def test_failed_download_keeps_partial_cache(tmp_path, run_hook):
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "makeself.sh").write_text("# partial cache\n", encoding="utf-8")

    result = run_hook(cache)

    assert result.returncode != 0
    assert run_hook.curl_log.read_text(encoding="utf-8").strip() == "called"
    assert [p.name for p in cache.iterdir()] == ["makeself.sh"]
    assert (cache / "makeself.sh").read_text(encoding="utf-8") == "# partial cache\n"


def test_missing_cache_directory_attempts_download(tmp_path, run_hook):
    cache = tmp_path / "cache"

    result = run_hook(cache)

    # 守卫只拦截"已存在但不是缓存"的目录：目录不存在时应直接进入下载步骤
    assert result.returncode != 0
    assert run_hook.curl_log.read_text(encoding="utf-8").strip() == "called"
    assert not cache.exists()


def _fake_makeself_archive(directory):
    """Build a tar.gz whose top-level makeself/ directory holds the two makeself scripts."""
    payload = directory / "payload"
    payload.mkdir()
    archive = directory / "fake.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for name in ("makeself.sh", "makeself-header.sh"):
            (payload / name).write_text("# fake\n", encoding="utf-8")
            tar.add(payload / name, arcname="makeself/" + name)
    return archive


def _run_download_hook(runner, cache, archive, script=None):
    """Run the hook while curl hands over `archive` instead of downloading (python is a no-op shim)."""
    script = hook_script() if script is None else script
    # curl 桩：把伪造归档复制到 -o 指定的输出文件后退出 0（下载"成功"）
    stub = (
        "#!/bin/bash\n"
        f'while [ $# -gt 0 ]; do if [ "$1" = -o ]; then cp "{archive}" "$2"; fi; shift; done\n'
        "exit 0\n"
    )
    python = runner.shims / "python"
    python.write_text("#!/bin/bash\nexit 0\n", encoding="utf-8")
    python.chmod(0o755)
    return runner(cache, script=script, curl_stub=stub)


def test_download_with_wrong_sha256_is_refused(tmp_path, run_hook):
    # 守卫：下载"成功"但归档与 pin 的 SHA256 不符时拒绝解压。回退（去掉 sha256sum -c 检查）后，
    # curl 交出的任何归档都会被解压进 SOLVER_MAKESELF_CACHE，并在提交时以其为 SOLVER_MAKESELF_PATH 跑 pytest
    cache = tmp_path / "cache"

    result = _run_download_hook(run_hook, cache, _fake_makeself_archive(tmp_path))

    assert result.returncode != 0, result.stdout + result.stderr
    assert "sha256 mismatch" in result.stderr
    assert not cache.exists()


def test_download_with_matching_sha256_populates_cache(tmp_path, run_hook):
    # 正向对照：pin 无法伪造，这里只把 payload 里的 pin 换成伪造归档的真实摘要，sha256sum -c、tar 与填充缓存
    # 都是 hook 原有逻辑；校验通过后 hook 应越过检查，把两个文件放进缓存目录后以 python 桩收尾（exit 0）
    archive = _fake_makeself_archive(tmp_path)
    script = hook_script()
    match = re.search(r'h="([0-9a-f]{64})"', script)
    assert match is not None, "the hook no longer embeds a SHA256 pin"
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    cache = tmp_path / "cache"

    result = _run_download_hook(
        run_hook, cache, archive, script.replace(match.group(1), digest)
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "sha256 mismatch" not in result.stderr
    assert sorted(p.name for p in cache.iterdir()) == [
        "makeself-header.sh",
        "makeself.sh",
    ]
