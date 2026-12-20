# 声明式冒烟框架（solver_smoke）

## 定位

参考 `ops-nn` 的 st 组织方式（用例声明就近放在算子目录）与 `ops-blas` 的集中加载/执行框架
（机制集中、目录只放数据），把冒烟测试拆成**声明**与**机制**两层：

- **声明（`tests/<op>/st/`）**：`cases.json` 描述用例参数、输入输出文件与**精度判据**；
  `golden.py` 只提供数值构造与 CPU 参考。不写流程代码。
- **机制（本目录）**：声明校验、数据生成、执行、比对、结果输出；CI 与本地共用同一入口。
- **数据（`tests/<op>/assets/data/`）**：runner 生成的 input/golden（以及需要提交的静态夹具）；
  测试二进制在仓库根目录下以 `./tests/<op>/assets/data/...` 相对路径读写。

目录契约（全仓库统一）：

```text
tests/<op>/
├── CMakeLists.txt        # 编译门控：if(SOLVER_TEST_ARCH ...)
├── <op>_test.cpp         # 设备侧测试程序（保持原位，构建输出仍是 build/tests/<op>/）
├── st/                   # 冒烟：cases.json + golden.py
├── ut/                   # Host 单元测试：test_host_*.py 及其资产
└── assets/data/          # 声明式套件的数据产物
```

已迁入本框架的算子不再保留 `data/gen_data.py` 与 `data/verify_result.py`；尚未迁移的算子
仍走旧路径（`build.sh --run`、`tests/<op>/run_tests.sh`、人工调试），由
`scripts/ci/smoke_suite.sh` 与 `build.sh` 按 `st/cases.json` 是否存在自动分流。

## 入口

```bash
# 运行单个算子的声明套件（CI 即此命令；--soc 自动映射架构标签）
python3 tests/common/solver_smoke/runner.py --op spotrf --build build --soc ascend910b3

# 显式指定架构标签（ascend910b 与 ascend910_93 同为 arch22，按标签门控更稳）
python3 tests/common/solver_smoke/runner.py --op cpotrf --build build --arch arch35

# 只生成数据，不执行（Host 自测 / 无 NPU 环境）
python3 tests/common/solver_smoke/runner.py --op spotrf --skip-run --soc ascend910b3

# 按名称选择用例（含 `smoke: false` 的大批量用例）
# 未设置 SOC_VERSION 时需指定 --soc 或 --arch，否则会跳过
python3 tests/common/solver_smoke/runner.py --op spotrf --case spotrf_16_lower --soc ascend910b3

# 无 NPU 的端到端回归：先执行上面的数据生成命令，再用桩二进制替换真实可执行文件
python3 tests/common/solver_smoke/runner.py --op spotrf --simulate /path/to/stub-dir --soc ascend910b3
```

行为约定：

- 输出每个用例一行 JSONL，加一行算子汇总；全部通过返回 0。
- `requires_arch` 不匹配当前架构时打印 `[INFO] ... skip.` 并返回 0（与 CMake 门控同语义）。
- 单算子超时：`--timeout` > `SMOKE_TEST_TIMEOUT_SECONDS` > `cases.json` 的 `deadline`；最终预算受 poll 的有符号 32 位毫秒上限约束（≤ 2147483 秒），超出在解析期拒绝。
- 设备号：`--device` > `NPU_DEVICE_ID` > `DEVICE_ID` > 0。

## 架构区分（编译期 + 执行期）

芯片名（ascend950/ascend910…）种类多且一对多映射到指令集，统一按**架构标签**声明：

| 标签 | SoC 前缀 | 说明 |
|---|---|---|
| `arch35` | ascend950* | dav-3500 |
| `arch22` | ascend910*（910b、910_93 等） | dav-2201 |
| `arch20` | ascend310p* | dav-2002 |

- **编译期**：根 `CMakeLists.txt` 的 `get_soc_arch_label()` 把 `--soc` 映射为
  `SOLVER_TEST_ARCH`，各算子 `CMakeLists.txt` 以
  `if(SOLVER_TEST_ARCH AND NOT SOLVER_TEST_ARCH STREQUAL "archXX")` 跳过不属于该架构的
  测试目标（message 文案仍是 `smoke_suite.sh` 识别的声明式跳过锚点）。
- **执行期**：`cases.json` 的 `requires_arch: ["arch35", "arch22"]` 声明套件支持的标签；
  runner 用 `ARCH_BY_SOC_PREFIX` 把 `--soc` 映射为标签后做精确匹配门控。
- 双架构算子在**同一份 cases.json** 里声明两个标签即可，用例集不按架构分目录；仅当某用例
  只适用于一种架构时在 case 级覆写。

## 声明契约（cases.json）

```jsonc
{
  "profile": "cholesky",              // "cli"（每用例独立生成/执行/比对）或 "cholesky"（公共 fixtures）
  "binary": "{op}_test",              // 可选，默认 {op}_test
  "deadline": 200,                    // 可选，单算子冒烟预算（秒）
  "requires_arch": ["arch22"],        // 可选，架构标签，需与 CMakeLists.txt 门控一致（有 UT 校验）
  "accuracy": { ... },                // 可选，套件级默认判据（见下）
  "argv": ["{device}", "{n}"],        // 命令行模板，可引用 {device} 与用例标量参数
  "cases": [
    {
      "name": "spotrf_16_lower",      // 必填且唯一
      "description": "...",
      "smoke": true,                  // false 表示不进 CI 默认集，只能 `--case <name>` 显式运行
      "n": 16, "uplo": "L", "seed": 42,
      "accuracy": { ... },            // 可选，用例级判据，覆盖套件级
      "inputs":  { "A": {"file": "A_gm.bin", "dtype": "float32", "shape": ["n", "n"]} },
      "outputs": { "A": {
          "file": "A_gm.bin", "dtype": "float32", "shape": ["n", "n"],
          "golden": "A_std.bin",      // relative / absolute 策略必填
          "input": "A",               // 后向判据的原输入；ormqr_backward_residual 中是原 C
          "factors": "V",             // ormqr_backward_residual 必填：引用 Householder A 输入
          "rhs": "B",                 // gels_backward_residual 必填：原 B 输入
          "rhs_output": "B_gm.bin",    // gels_backward_residual 必填：独立设备 B 回读文件，不得与 X 同名
          "triangle": "lower",        // residual 策略必填
          "pivots": "W",              // lu_residual 必填（引用 int32 主元输出）
          "aux": {"file": "tau.bin", "dtype": "complex64", "shape": [1, "k"]},
                                      // 内联辅助输出声明，从 output/ 读取：QR 三策略必填，
                                      // eigen_residual 可选（jobz=V 声明特征向量后追加残差/正交性判据）
          "unitary_q": {"file": "Q_gm.bin", "dtype": "float32", "shape": ["nq", "nq"]},
                                      // ormqr_backward_residual 必填：设备 sorgqr/cungqr 生成的显式 Q，
                                      // 仅供 op2 构造，不作为独立输出再跑精度判据
          "accuracy": {               // 可选，操作数级判据，覆盖用例级
            "strategy": "residual",
            "residual_limit": 16.0,
            "diagonal_positive": true
          }
      } }
    }
  ]
}
```

校验要点（`cases.py`）：名称唯一、参数签名不重复（`smoke: false` 不参与）、dtype 限于
`complex64/float32/float64/int32`、文件名只能是平铺 `[A-Za-z0-9_.-]`、argv 渲染后
必须是安全标量（防注入）、`requires_arch` ⊆ {arch20, arch22, arch35}、每个输出必须能
解析出带 `strategy` 的 accuracy 块；accuracy 块只接受框架定义的键（拼写错误在加载期
报错，不会静默回落默认阈值），阈值须为非负有限数（`1e309` 与超出 float 表示范围的
JSON 整数同样在加载期拒绝），显式 `null` 也在加载期拒绝——仅 `dqrt01_cap` 例外，
其 `null` 表示不封顶（`mismatch_rate: null` 同样拒绝；「缺省」指键缺失，而非显式置 null）。

## 精度声明（accuracy）

判据按 **套件 → 用例 → 操作数** 三层合并（后者覆盖前者的同名键），`strategy` 必须显式
声明；阈值缺省（键缺失）时按输出的 `dtype` 取 `DEFAULT_ACCURACY` 默认值，显式 `null`
不视为缺省。

| 策略 | 语义 | 默认值 |
|---|---|---|
| `relative` | 尺度相对误差：\|Δ\| ≤ rtol·max\|ref\|，可配 `mismatch_rate` 占比上限；参考全零直接失败 | float32/complex64 `rtol=2^-13`，float64 `rtol=2^-26`，int32 精确匹配 |
| `absolute` | 逐元素绝对误差：\|Δ\| ≤ atol，可配 `mismatch_rate` | float32/complex64 `atol=2^-13`，float64 `atol=2^-26` |
| `residual` | Cholesky 后向残差：\|L·Lᵀ−A\|₁ / (n·\|A\|₁·eps) ≤ `residual_limit`；比对三角区域 | `residual_limit=16`（LAPACK potrf 后向误差界） |
| `lu_residual` | LU 后向判据：按设备主元（`pivots` 引用的 int32 输出）重排 P·A，与存储 dtype 重建的 L·U 逐元素比较 \|Δ\| ≤ rtol·\|P·A\|，可配 `mismatch_rate`；零参考位置退化为绝对误差（#703），非有限因子/乘积硬失败，`pivots` 非整数 dtype 硬失败；需 `input` 与 `pivots` | float32/complex64 `rtol=2^-13`，float64/complex128 `rtol=2^-26`，`mismatch_rate=0` |
| `pivot` | 主元范围：输出的每个 one-based 主元须为整数 dtype 且落在 \[i+1, rows\]（rows 取 `input` 矩阵行数），非整数 dtype 直接判负；需 `input` | 无阈值（纯合法性判定） |
| `inverse_residual` | 求逆后向判据：`input` 与逆输出逐 batch 相乘（加宽累加后回落存储 dtype，#703 溢出硬失败）与单位阵逐元素 \|Δ\| ≤ atol+rtol·\|ref\| 比对，超差占比 ≤ `mismatch_rate`；非有限输入/输出/乘积与整块全零逆输出（#703）硬失败，不计入占比；shape 支持 `[batch, rows, columns]`；需 `input` | float32/complex64/float64 `rtol=atol=5e-3`、`mismatch_rate=1e-4`（对齐存量 verify_utils） |
| `qr_residual` | 经 LAPACK 由紧凑因子+`aux` 反射系数重建 Q；float32 仅执行 sgeqrf SQRT01：\|R−QᵀA\|₁/(m·\|A\|₁·eps) ≤ max(`dqrt01_factor`·ratio_cpu, `dqrt01_floor`)，无 cap；complex64/complex128 保留 cgeqrf 的 DQRT01、重构（含 ULP 硬限）和正交性三门；因子/tau 非有限硬失败；需 `input` 与 `aux` | float32 `eps=2^-24`、`dqrt01_factor=5`、`dqrt01_floor=0.1`、`dqrt01_cap=null`；complex64 `rtol=atol=2^-13`、`mismatch_rate=0.01`、`dqrt01_factor=10`、`dqrt01_floor=10`、`dqrt01_cap=30`、`ulp_factor=32`、`hard_limit_floor=1e-2`、`ortho_tol=1e-4` |
| `q_unitary_residual` | sorgqr/cungqr SQRT02：\|I−QᵀQ\|₁/(m·eps) ≤ max(`unitary_factor`·ratio_cpu, `unitary_floor`)，复数用 Qᴴ；允许 k<n，tau 长度超过 min(m,n) 硬失败；复数 Q 额外与同反射子 CPU Q 比较（rtol=2e-4、atol=3e-5），拒绝无关酉矩阵；需 Householder `input` 与 tau `aux` | float32/complex64 `eps=2^-24`、`unitary_factor=5`、`unitary_floor=1.5` |
| `ormqr_backward_residual` | sormqr/cunmqr SQRT03：被测 op1 与**设备 sorgqr/cungqr 显式 Q** 构造的 op2 比较，\|op2−op1\|₁/(nq·\|C\|₁·eps) ≤ max(`multiply_factor`·ratio_cpu, `multiply_floor`)；CPU org2r/ung2r 只算 ratio_cpu，复数 C 转置为共轭转置；需原 C `input`、Householder A `factors`、tau `aux`、设备 Q `unitary_q` 及用例标量 `side`/`trans` | float32/complex64 `eps=2^-24`、`multiply_factor=5`、`multiply_floor=0.1` |
| `gels_backward_residual` | CCgels：方阵逐 RHS 后向残差取最大值，超定问题用法方程残差 \|(B−AX)ᴴA\|₁/(\|A\|₁·\|B\|₁·max(m,n,nrhs)·eps)；需 A `input`、原 B `rhs` 与独立设备 B 回读 `rhs_output`，B 逐位不变且文件名不得与 X 相同；CPU cgels 只算 ratio_cpu | complex64 `eps=2^-24`；方阵 `gels_factor=5`、`gels_floor=0.015`，超定 `gels_factor=10`、`gels_floor=0` |
| `eigen_residual` | Hermitian 特征分解四判据（对应存量 cheevj verify 脚本）：升序 `diff(W) >= −sort_atol`；特征值逐元素 `\|W−golden\| <= eigen_atol·min(1, max\|golden\|) + eigen_rtol·\|golden\|`（绝对容差随整体量级缩放，#852）；声明 `aux`（特征向量 V）时追加后向残差 `\|\|A@V−V·diag(W)\|\|_F/\|\|A\|\|_F <= residual_tol`（零矩阵回落 1）与正交性 `max\|VᴴV−I\| <= ortho_tol`（#780）——`matrix_kind` 声明的结构由 `apply_hermitian` 逐条核验后才走快速路径；不声明 `aux`（如 jobz=N）只执行前两判据；非有限或非实（虚部非零）特征值、非有限基直接判负（零虚部的复数存储仍可用）；需 `input` 与 `golden`，`triangle` 重建完整矩阵 | float32/complex64/float64 `eigen_atol=eigen_rtol=5e-3`、`sort_atol=1e-5`、`residual_tol=ortho_tol=1e-2` |

公共开关：

- `triangle`（操作数字段）：`residual` 必填并限定比对区域；`relative`/`absolute` 未声明时比对全矩阵。
- `diagonal_positive`：要求因子对角元实部为正；`relative`/`absolute` 声明 triangle 时默认开启。
- `mismatch_rate` ∈ [0,1]：允许超阈值元素占比，默认 0（全部须通过）。

MERE/MARE 始终作为诊断输出在 JSONL 中记录。所有二进制读取走
`verify_utils.read_binary_strict`，截断/脏字节直接失败。

## 两个 profile

- **cli**：`golden.py`（位于 `tests/<op>/st/`）实现 `gen_inputs(case, rng)` 与
  `golden(case, inputs)`；输入写到 `assets/data/input/<file>`，参考写到
  `assets/data/golden/<golden>`；逐用例执行、按 accuracy 判据比对
  `assets/data/output/<file>`。
- **cholesky**：`golden.py` 只实现 `case_spec(case)`，把声明字段映射为公共
  `CaseSpec`，复用 `tests/utils/cholesky/fixtures.py` 的 manifest 生成与 LAPACK
  后向残差判据；整表生成一次、执行一次、整表比对。适合多参数组合（n/nrhs/batch/
  uplo/padding）的批量覆盖。

## 新增算子

1. 在 `tests/<op>/st/` 写 `cases.json`（用例 + accuracy 声明）与 `golden.py`（数值构造/参考）。
2. 在 `tests/<op>/CMakeLists.txt` 用 `SOLVER_TEST_ARCH` 门控与 `requires_arch` 保持一致。
3. `python3 tests/common/solver_smoke/runner.py --op <op> --skip-run --soc <soc>` 验证生成。
4. `build.sh` / `scripts/ci/smoke_suite.sh` 自动识别 `st/cases.json`，无需改 CI 脚本。
5. `tests/common/test_host_solver_smoke.py` 对真实声明套件做契约与门控一致性校验
   （新算子目录加入其套件清单）。

## 自测

```bash
python3 -m pytest -q tests/common/test_host_solver_smoke.py tests/common/test_host_ci_smoke.py tests/common/test_host_qr_declared.py
python3 -m pytest -q tests/complex_qr/ut/test_host_complex_qr_declared.py tests/complex_qr/ut/test_host_complex_qr_file_case.py
```
