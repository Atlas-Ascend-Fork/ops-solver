# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Declared smoke suites: generate, execute and compare with one command.

CI 冒烟与本地自测共用本入口（机制集中在公共模块，用例声明就近在算子 st/ 目录）::

    python3 tests/common/solver_smoke/runner.py --op spotrf --build build

流程：读取 ``tests/<op>/st/cases.json`` → 由 ``tests/<op>/st/golden.py``（cholesky
profile 则用公共 fixtures）生成输入与参考到 ``tests/<op>/assets/data`` → 运行
``build/tests/<op>/<op>_test`` → 按声明精度策略公共比对判定 → 每用例一行 JSONL
结果加算子汇总，全部通过时退出码为 0。

架构门控：``requires_arch`` 声明用例适用的架构标签（arch20/arch22/arch35）。
``--soc``（默认 ``$SOC_VERSION``）经 :func:`soc_to_arch` 映射为标签后比对；也可用
``--arch`` 直接给定。芯片名（ascend910b/910_93 同属 arch22）只在这里出现一次。

``--simulate <dir>`` 用该目录下的桩二进制替换真实可执行文件，并把数据复制到临时
仓库根执行，使整条链路可在无 NPU 环境端到端回归（Host UT 使用），同时不污染真实
``tests/<op>/assets/data`` 目录。
"""

import argparse
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from hashlib import sha256
from pathlib import Path

_SMOKE_DIR = Path(__file__).resolve().parent
_COMMON_DIR = _SMOKE_DIR.parent
_TEST_DIR = _COMMON_DIR.parent
_ROOT = str(_TEST_DIR.parent)
for _path in (_ROOT, str(_COMMON_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from solver_smoke import cases as case_decl  # noqa: E402
from solver_smoke import compare, generator, operands  # noqa: E402

CHOLESKY_UTIL_DIR = _TEST_DIR / "utils" / "cholesky"
DEFAULT_DEADLINE_SECONDS = 180
# SoC 名 → 架构标签：与根 CMakeLists.txt 的 get_soc_arch_label 一致。
ARCH_BY_SOC_PREFIX = (
    ("ascend950", "arch35"),
    ("ascend910", "arch22"),
    ("ascend310p", "arch20"),
)


class SkippedSuite(Exception):
    """Raised when the declared architecture gate excludes this operator on the runner."""


def soc_to_arch(soc_version):
    """Map a SoC name (e.g. ``ascend910b``) onto its architecture label (``arch22``)."""
    lowered = (soc_version or "").strip().lower()
    for prefix, label in ARCH_BY_SOC_PREFIX:
        if lowered.startswith(prefix):
            return label
    return ""


def load_fixtures():
    """Import the shared Cholesky fixture helpers used by the fixture profile."""
    path = str(CHOLESKY_UTIL_DIR)
    if path not in sys.path:
        sys.path.insert(0, path)
    import fixtures  # noqa: PLC0415

    return fixtures


def load_suite(op_dir):
    """Return the validated ``(suite, golden)`` pair for one operator directory."""
    op_dir = Path(op_dir)
    if not op_dir.is_dir():
        raise FileNotFoundError(f"operator test directory is absent: {op_dir}")
    return case_decl.load(op_dir), generator.load_golden(op_dir)


def select_cases(suite, only=None):
    """Smoke-declared cases, or an explicitly named subset of all declared cases.

    ``smoke: false`` 的用例（大批量、长耗时）默认不进 CI 选择集，但可通过 ``--case``
    显式点名运行：这样声明本身就是可执行入口，而不是只能留在文件里的死配置。
    """
    if only:
        known = {case["name"] for case in suite.cases}
        unknown = sorted(set(only) - known)
        if unknown:
            raise ValueError(f"undeclared smoke case(s): {', '.join(unknown)}")
        order = {name: position for position, name in enumerate(only)}
        return sorted(
            [case for case in suite.cases if case["name"] in order],
            key=lambda case: order[case["name"]],
        )
    selected = case_decl.smoke_cases(suite)
    if not selected:
        raise ValueError("cases.json declares no smoke cases")
    return selected


def binary_path(build_dir, op, suite):
    """Located executable of one operator suite; None when the build skipped it."""
    return Path(build_dir) / "tests" / op / suite.binary.format(op=op)


def deadline_seconds(suite, override=None):
    """Per-operator budget: CLI flag > SMOKE_TEST_TIMEOUT_SECONDS > cases.json."""
    env = os.environ.get("SMOKE_TEST_TIMEOUT_SECONDS", "")
    value = (
        override
        if override is not None
        else env or suite.deadline or DEFAULT_DEADLINE_SECONDS
    )
    try:
        budget = int(value)
    except ValueError as error:
        raise ValueError(
            f"timeout must be an integer number of seconds, got {value!r}"
        ) from error
    if budget < 1:
        raise ValueError(f"timeout must be positive, got {budget}")
    # subprocess captures both pipes using poll(), whose timeout is signed int milliseconds.
    if budget > (2**31 - 1) // 1000:
        raise ValueError(f"timeout exceeds the poll limit: {budget} seconds")
    return budget


def _scalar_case_values(case):
    """Collect the scalar template parameters of one case (skip metadata and containers)."""
    values = {}
    for key, item in case.items():
        if key in case_decl.META_KEYS:
            continue
        if isinstance(item, bool) or not isinstance(item, (int, float, str)):
            continue
        values[key] = item
    return values


def build_argv(suite, case, device):
    """Render the case (or suite) argv template with ``{device}`` and scalar parameters."""
    values = _scalar_case_values(case)
    argv = []
    for token in case.get("argv", suite.argv):
        text = str(token).replace("{device}", str(device))
        try:
            rendered = text.format(**values)
        except (
            KeyError,
            IndexError,
            ValueError,
            AttributeError,
            TypeError,
            OverflowError,
        ) as error:
            raise ValueError(
                f"case {case['name']}: argv token {token!r} is invalid: {error}"
            ) from error
        if "{" in rendered or not case_decl.safe_token(rendered):
            raise ValueError(
                f"case {case['name']}: rendered argv token {rendered!r} is not a safe scalar"
            )
        argv.append(rendered)
    return argv


def run_binary(binary, argv, cwd, timeout):
    """Execute one test binary; return ``(passed, detail, elapsed)``."""
    command = [str(binary), *[str(item) for item in argv]]
    logging.info("$ %s", " ".join(command))
    started = time.monotonic()
    try:
        completed = subprocess.run(
            command,
            cwd=str(cwd),
            capture_output=True,
            text=True,
            errors="backslashreplace",
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return False, f"timeout after {timeout}s", time.monotonic() - started
    except OSError as error:
        return False, f"execution failed: {error}", time.monotonic() - started
    output = (completed.stdout + completed.stderr).strip()
    return (
        completed.returncode == 0,
        f"exit={completed.returncode} {output[-1500:]}",
        time.monotonic() - started,
    )


def _declared_path(data_dir, folder, owner, file_name):
    """Join a validated declaration file name onto one data subdirectory."""
    return Path(data_dir) / folder / case_decl.check_filename(file_name, owner)


def _check_eigen_binding(path, original, reference, owner):
    """Legacy spectra may lack a binding. Check both arrays when present."""
    if path is None:
        raise ValueError(f"{owner}: strategy eigen_residual needs a golden file")
    identity = path.with_suffix(".sha256")
    if not identity.is_file():
        return
    expected = identity.read_text(encoding="ascii").split()
    actual = [sha256(original).hexdigest(), sha256(reference).hexdigest()]
    if expected != actual:
        raise ValueError(
            f"{owner}: eigenvalue reference mismatch; regenerate input and golden files"
        )


def _read_input(case, data_dir, owner, input_name):
    """Read one declared input operand of a CLI case for backward comparison."""
    inputs = case.get("inputs", {})
    if input_name not in inputs:
        raise ValueError(f"{owner}: refers to unknown input {input_name!r}")
    spec = inputs[input_name]
    input_owner = f"{owner}.input.{input_name}"
    return compare.read_matrix(
        _declared_path(
            data_dir, "input", input_owner, case_decl.operand_file(spec, input_owner)
        ),
        case_decl.storage_dtype(spec["dtype"], input_owner),
        operands.operand_shape(spec, case),
    )


def compare_cli_case(op, case, data_dir, declared, suite=None):
    """Compare every declared output operand of one CLI-profile case."""
    suite = suite or case_decl.Suite(profile=case_decl.CLI_PROFILE)
    results = []
    for name, operand in declared.items():
        spec = {**operand, "name": name}
        owner = f"{op}/{case['name']}.outputs.{name}"
        shape = operands.operand_shape(spec, case)
        dtype = case_decl.storage_dtype(spec["dtype"], owner)
        accuracy = case_decl.resolve_accuracy(
            suite.accuracy, case.get("accuracy") or {}, operand, dtype, owner
        )
        actual = compare.read_matrix(
            _declared_path(data_dir, "output", owner, spec["file"]), dtype, shape
        )
        reference = None
        golden_path = None
        golden_file = spec.get("golden")
        if golden_file:
            golden_path = _declared_path(
                data_dir, "golden", f"{owner}.golden", golden_file
            )
            reference = compare.read_matrix(golden_path, dtype, shape)
        original = None
        if spec.get("input"):
            original = _read_input(case, data_dir, owner, spec["input"])
        if spec.get("rhs"):
            rhs_name = spec.get("rhs")
            params_rhs = _read_input(case, data_dir, owner, rhs_name)
            rhs_spec = case.get("inputs", {}).get(rhs_name)
            if rhs_spec is None:
                raise ValueError(f"{owner}: refers to unknown RHS input {rhs_name!r}")
            rhs_output = spec.get("rhs_output", rhs_spec.get("file"))
            params_rhs_after = compare.read_matrix(
                _declared_path(data_dir, "output", owner, rhs_output),
                dtype,
                operands.operand_shape(rhs_spec, case),
            )
        else:
            params_rhs = None
            params_rhs_after = None
        # QR 乘法后向（sormqr）需要第二份输入：Householder 因子 A（与 C 分列声明）。
        params = {}
        if spec.get("factors"):
            params["factors"] = _read_input(case, data_dir, owner, spec["factors"])
        # 用例标量（side/trans）供 ormqr_backward_residual 判定 op(Q) 方向。
        for key in ("side", "trans"):
            if key in case:
                params[key] = case[key]
        if spec.get("unitary_q"):
            q_spec = {**spec["unitary_q"], "name": f"{name}.unitary_q"}
            q_owner = f"{op}/{case['name']}.outputs.{q_spec['name']}"
            params["unitary_q"] = compare.read_matrix(
                _declared_path(
                    data_dir,
                    "output",
                    q_owner,
                    case_decl.operand_file(q_spec, q_owner),
                ),
                case_decl.storage_dtype(q_spec["dtype"], q_owner),
                operands.operand_shape(q_spec, case),
            )
        if accuracy.get("strategy") == "eigen_residual":
            _check_eigen_binding(golden_path, original, reference, owner)
        pivots = None
        if spec.get("pivots"):
            pivot_operand = declared.get(spec["pivots"])
            if pivot_operand is None:
                raise ValueError(
                    f"{owner}: refers to unknown output {spec['pivots']!r}"
                )
            pivot_owner = f"{op}/{case['name']}.outputs.{spec['pivots']}"
            pivot_shape = operands.operand_shape(pivot_operand, case)
            pivots = compare.read_matrix(
                _declared_path(
                    data_dir,
                    "output",
                    pivot_owner,
                    case_decl.operand_file(pivot_operand, pivot_owner),
                ),
                case_decl.storage_dtype(pivot_operand["dtype"], pivot_owner),
                pivot_shape,
            )
        aux = None
        if spec.get("aux"):
            # 'aux' 内联声明辅助操作数（QR 的 tau 向量）：设备写在 output/ 下，
            # 形状与 dtype 由声明自身给出，不参与独立判定。
            aux_spec = {**spec["aux"], "name": f"{name}.aux"}
            aux_owner = f"{op}/{case['name']}.outputs.{aux_spec['name']}"
            aux = compare.read_matrix(
                _declared_path(
                    data_dir,
                    "output",
                    aux_owner,
                    case_decl.operand_file(aux_spec, aux_owner),
                ),
                case_decl.storage_dtype(aux_spec["dtype"], aux_owner),
                operands.operand_shape(aux_spec, case),
            )
        if params_rhs is not None:
            params["rhs"] = params_rhs
            params["rhs_after"] = params_rhs_after
        passed, detail = compare.compare_operand(
            spec, actual, reference, original, accuracy, pivots, aux, params
        )
        results.append({"passed": passed, **detail})
    return results


def _failure_candidates(message, mapping):
    """Map a fixtures error mentioning case ``<index>`` back to declared names."""
    text = message or ""
    matched_indices = set()
    suffix_match = re.search(r":\s*(\d+)(?:/[A-Za-z_]+)?\s*$", text)
    if suffix_match is not None:
        matched_indices.add(suffix_match.group(1))
    matched_indices.update(
        re.findall(r"(?:^|[/\\])(\d+)-[A-Za-z0-9_]+\.(?:bin|npz)\b", text)
    )
    candidates = {
        name for name, index in mapping.items() if str(index) in matched_indices
    }
    return candidates or set(mapping)


def run_fixture_suite(
    op, golden, selected, data_dir, binary, budget, skip_run, cwd, device=None
):
    """Generate once, execute once and verify the whole declared manifest."""
    if not skip_run:
        device = _device(device)
    fixtures = load_fixtures()
    mapping = generator.generate_fixture_suite(op, golden, selected, data_dir, fixtures)
    if skip_run:
        return [
            {"case": name, "passed": True, "detail": "generated"} for name in mapping
        ]
    if not Path(binary).is_file():
        return [
            {
                "case": name,
                "passed": False,
                "detail": f"missing test executable: {binary}",
            }
            for name in mapping
        ]
    passed, detail, _elapsed = run_binary(binary, [str(device)], cwd, budget)
    if not passed:
        return [{"case": name, "passed": False, "detail": detail} for name in mapping]
    try:
        # manifest 只含声明子集，因此不能用 require_complete（它校验全量 ST spec）。
        # 判据用的算子名必须与 generate 一致，取 golden.OP（如 cpotrf_950 → "cpotrf"），
        # 目录名只决定数据路径。
        fixtures.verify(
            Path(data_dir),
            op=fixtures.normalize_op_name(getattr(golden, "OP", op)),
        )
    except (RuntimeError, ValueError, OSError) as error:
        culprit = _failure_candidates(str(error), mapping)
        return [
            {
                "case": name,
                "passed": False,
                "detail": str(error)
                if name in culprit
                else f"aborted by earlier failure: {error}",
            }
            for name in mapping
        ]
    return [{"case": name, "passed": True, "detail": detail} for name in mapping]


def run_cli_suite(
    op, suite, golden, selected, data_dir, binary, budget, skip_run, cwd, device=None
):
    """Generate, execute and compare each declared CLI case independently."""
    if not skip_run:
        device = _device(device)
    results = []
    spent = 0.0
    for case in selected:
        record = {"case": case["name"], "profile": suite.profile}
        remaining = budget - spent
        if not skip_run and remaining <= 0:
            detail = f"deadline {budget}s exhausted before this case"
            results.append({**record, "passed": False, "detail": detail})
            continue
        generator.generate_cli_case(op, golden, case, data_dir)
        generator.clear_output(data_dir)
        if skip_run:
            results.append({**record, "passed": True, "detail": "generated"})
            continue
        if not Path(binary).is_file():
            detail = f"missing test executable: {binary}"
            results.append({**record, "passed": False, "detail": detail})
            continue
        argv = build_argv(suite, case, device)
        passed, detail, elapsed = run_binary(binary, argv, cwd, remaining)
        spent += elapsed
        record = {**record, "passed": passed, "detail": detail}
        if passed:
            try:
                comparisons = compare_cli_case(
                    op, case, data_dir, case.get("outputs", {}), suite
                )
            except (OSError, ValueError) as error:
                results.append({**record, "passed": False, "detail": str(error)})
                continue
            record["comparisons"] = comparisons
            record["passed"] = all(item["passed"] for item in comparisons)
            if not record["passed"]:
                record["detail"] = compare.as_json(
                    [item for item in comparisons if not item["passed"]]
                )
        results.append(record)
    return results


def _device(explicit=None):
    """Device id: explicit ``--device`` argument wins over the CI environment."""
    value = explicit
    if value is None:
        value = os.environ.get("NPU_DEVICE_ID", os.environ.get("DEVICE_ID", "0"))
    try:
        device = int(value)
    except ValueError as error:
        raise ValueError(f"invalid device id: {value!r}") from error
    if not 0 <= device <= 2**31 - 1:
        raise ValueError(f"device id must fit a non-negative int32, got {device}")
    return device


def stage_data(op, data_dir, assets_dir):
    """Copy declared data into a temporary repo root so stubs never touch the tree."""
    staging = Path(tempfile.mkdtemp(prefix=f"solver-smoke-{op}-"))
    try:
        _copy_assets(staging, op, data_dir, assets_dir)
    except OSError:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return staging


def _copy_assets(staging, op, data_dir, assets_dir):
    assets_root = staging / "tests" / op / "assets"
    target = assets_root / "data"
    declared_assets = Path(assets_dir)

    def ignore_output(directory, _entries):
        if Path(directory) in (data_dir, declared_assets / "data"):
            return {"output"}
        return set()

    assets_root.mkdir(parents=True, exist_ok=True)
    if data_dir.exists() and data_dir != declared_assets / "data":
        shutil.copytree(data_dir, target, ignore=ignore_output)
    if declared_assets.is_dir():
        shutil.copytree(
            declared_assets, assets_root, dirs_exist_ok=True, ignore=ignore_output
        )
    (target / "output").mkdir(parents=True, exist_ok=True)


def _select_for_arch(suite, only, arch, gate_name):
    """Apply the suite gate before restricting explicitly selected cases."""
    if not suite.supports_arch(arch):
        raise SkippedSuite(
            f"declared unsupported on {gate_name} (requires_arch={list(suite.requires_arch)})"
        )
    selected = select_cases(suite, only)
    selected = [
        case
        for case in selected
        if not case.get("requires_arch") or arch in case["requires_arch"]
    ]
    if not selected:
        raise SkippedSuite(f"no selected cases support {gate_name}")
    return selected


def run_suite(
    repo_root,
    op,
    build_dir,
    *,
    only=None,
    skip_run=False,
    simulate_dir=None,
    timeout=None,
    soc=None,
    arch=None,
    device=None,
):
    """Run the declared smoke suite of one operator and return per-case records."""
    op_dir = Path(repo_root) / "tests" / op
    suite, golden = load_suite(op_dir)
    if arch is None:
        soc = os.environ.get("SOC_VERSION", "") if soc is None else soc
        arch = soc_to_arch(soc)
        gate_name = soc or "unknown SoC"
    else:
        gate_name = arch
    selected = _select_for_arch(suite, only, arch, gate_name)
    budget = deadline_seconds(suite, timeout)
    device = None if skip_run else _device(device)
    assets_dir = op_dir / "assets"
    data_dir = assets_dir / "data"
    binary = binary_path(build_dir, op, suite).resolve()
    cwd = Path(repo_root).resolve()
    staging = None
    if simulate_dir:
        stub = Path(simulate_dir) / suite.binary.format(op=op)
        if not stub.is_file():
            raise FileNotFoundError(f"simulated test executable is missing: {stub}")
        binary = stub.resolve()
        staging = stage_data(op, data_dir, assets_dir)
        data_dir = staging / "tests" / op / "assets" / "data"
        cwd = staging
    elif not skip_run and getattr(golden, "ISOLATE_SMOKE_DATA", False):
        staging = Path(tempfile.mkdtemp(prefix=f"solver-smoke-{op}-"))
        data_dir = staging / "tests" / op / "assets" / "data"
        cwd = staging
    else:
        generator.clear_output(data_dir)
    try:
        if simulate_dir and not skip_run and not os.access(binary, os.X_OK):
            # 仅给临时副本补执行权限，保留调用者提供的桩文件。
            staged_binary = staging / binary.name
            shutil.copyfile(binary, staged_binary)
            staged_binary.chmod(0o700)
            binary = staged_binary
        if suite.profile == case_decl.FIXTURE_PROFILE:
            # File indices are local to this run. Seeds follow the declaration order.
            positions = {case["name"]: i for i, case in enumerate(suite.cases)}
            selected = [
                {**case, "_seed_index": positions[case["name"]]} for case in selected
            ]
            return run_fixture_suite(
                op, golden, selected, data_dir, binary, budget, skip_run, cwd, device
            )
        return run_cli_suite(
            op, suite, golden, selected, data_dir, binary, budget, skip_run, cwd, device
        )
    finally:
        if staging is not None:
            shutil.rmtree(staging, ignore_errors=True)


def emit(op, results, stream=sys.stdout):
    """Write one JSONL record per case plus the operator summary; return success."""
    for record in results:
        stream.write(compare.as_json({"op": op, **record}) + "\n")
    summary = compare.summary_record(op, results)
    stream.write(compare.as_json(summary) + "\n")
    return bool(results) and summary["failed"] == 0


def _arg_parser():
    parser = argparse.ArgumentParser(
        description="Run declared smoke cases for one operator."
    )
    parser.add_argument("--op", required=True, help="operator name under tests/")
    parser.add_argument(
        "--build", default="build", help="build directory containing tests/<op>/"
    )
    parser.add_argument("--root", default=_ROOT, help="repository root")
    parser.add_argument(
        "--device",
        type=int,
        default=None,
        help="NPU device id (default: $NPU_DEVICE_ID or 0)",
    )
    parser.add_argument(
        "--case", action="append", help="run only the named case (repeatable)"
    )
    parser.add_argument(
        "--arch",
        default=None,
        choices=list(case_decl.ARCHES),
        help="architecture label gate (default: derived from --soc/$SOC_VERSION)",
    )
    parser.add_argument(
        "--timeout", type=int, default=None, help="per-operator deadline in seconds"
    )
    parser.add_argument(
        "--skip-run", action="store_true", help="generate only (host self-check)"
    )
    parser.add_argument(
        "--simulate", default=None, help="directory with a stub binary (CI self-test)"
    )
    parser.add_argument(
        "--soc",
        default=None,
        help="SoC name mapped to an architecture label for the gate (default: $SOC_VERSION)",
    )
    return parser


def main(argv=None):
    """CLI entry: parse flags, run one operator suite, and emit the JSONL report."""
    args = _arg_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stderr)
    logging.getLogger("solver_smoke.stderr").handlers = [
        logging.StreamHandler(sys.stderr)
    ]
    logging.getLogger("solver_smoke.stderr").propagate = False
    try:
        results = run_suite(
            args.root,
            args.op,
            args.build,
            only=args.case,
            skip_run=args.skip_run,
            simulate_dir=args.simulate,
            timeout=args.timeout,
            soc=args.soc,
            arch=args.arch,
            device=args.device,
        )
    except SkippedSuite as error:
        logging.info("[INFO] %s: %s, skip.", args.op, error)
        return 0
    except (
        ValueError,
        OSError,
        RuntimeError,
        subprocess.SubprocessError,
    ) as error:
        logging.getLogger("solver_smoke.stderr").error("[ERROR] %s: %s", args.op, error)
        return 2
    return 0 if emit(args.op, results) else 1


if __name__ == "__main__":
    sys.exit(main())
