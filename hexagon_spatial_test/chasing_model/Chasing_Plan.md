# Chasing Model 实施计划（初步草案）

> 状态：**初步计划，未开始实现**。本文只记录 chasing 模型的实施口径、文件规划、验证与判据；不改代码、不跑实验。
>
> 范围：`recon/hex-model`。背景与总体计划见 `chasing_model/PLAN.md`；直接 stencil 迁移见
> `chasing_model/DirectStencilMigrationPlan.md`；审查交接走 `EVALUATE.md`（当前最新 §49，下一条 §50）。
> 约束以仓库根 `AGENTS.md`、`quality_checks_spec.md`、`docstring_spec.md` 为准。

## 0. 决策与定位

- **暂不做 natal 产品适配**：natal 主干仍在持续优化，本项目当前不修改 natal 产品代码，也不新增产品依赖。
- **专注 chasing model 实现**：迁移后端（方案 A、CuPy、Rust stencil）已完成并验证；本轮把工作重心转到
  抑制型驱动 + 随机空间过程 + chasing 空间可视化。
- **chasing 的含义**：在随机、均一环境、无额外 refuge 的大场中，抑制型驱动无法彻底清除 WT，形成持续的
  空间共存/移动抑制前沿。论文的 hex 模型是确定性、无随机，不能产生 chasing；本项目是在 natal 的随机
  框架上补随机性，**不是**逐图复现论文的 chasing（论文没有 chasing 图）。

### 0.1 已锁定的首轮口径（用户确认）

| 决策项 | 结论 |
|---|---|
| 遗传模型 | **homing drive 抑制型 + R2**：`WW/WD/W-R2/DD/D-R2/R2-R2`；无 W 的雌性不育；无 r1；具体驱动参数待通知 |
| 随机性 | **先做连续采样**：沿用现有 Beta/Gamma/Poisson/多项连续采样；暂不切换到离散/个体随机 |
| 生活史 | **保持 natal 的 1 tick R-S-A**；不引入 generation mode，不改 tick 语义 |
| S1 场地 | **61×61** |
| 核 | **`kernel_size=11 / avd=3`**（大核） |
| 迁移后端 | **`python_based` + `rust_based`**：分别对应 CuPy `gpu_stencil` 与 Rust `rust_stencil` |
| 一致性检验 | **本轮不做**：不比较两个 GPU 后端的分布/矩/Energy/MMD/C2ST |
| HTML | **四行时间滑块 hex 热图**（D 频率 / R2 频率 / WT log / total log）；由独立 `scripts/chasing_test.py` 生成，不复用一致性 demo |
| 代码承载 | 新建 `scripts/chasing_test.py`（单脚本：抑制模型、运行、热图、计时），不改现有迁移对照 demo |

## 1. 模型口径（首轮默认值）

| 项 | 首轮默认 | 说明 |
|---|---|---|
| 空间 | 61×61 hex，`wrap=False` | 非周期边界，越界丢弃并按 `Z_s` 重归一化 |
| 迁移 | `migration_rate=1.0`，`python_based` + `rust_based` | 分别用 CuPy `gpu_stencil` 与 Rust `rust_stencil`；不跑 CPU CSR |
| 核 | **`kernel_size=11 / avd=3`** | 首轮锁定大核；S2 如需再扩展其他核 |
| 基因型 | `WW/WD/W-R2/DD/D-R2/R2-R2` | 索引 0–5；R2 为非功能抗性 |
| 驱动张量 | 6 型 homing 张量（含 R2） | 缓存 `homing_tensor_6type_wd_r2.npy`；具体驱动参数待通知 |
| 雌性生育力 | `[1, 1, 1, 0, 0, 0]` | DD/D-R2/R2-R2 雌性不育；D 携带者有 0.95 适合度代价 |
| 雄性生育力 | 全部可育 | D 携带者同样承受 0.95 适合度代价 |
| 生存/老化 | 沿用现有 2 幼 + 5 雄 + 8 雌 | R-S-A 顺序与现有 demo 一致 |
| 初始态 | 纯 WT 平衡年龄结构 | 年龄 0 初始为 0，靠 burn-in 建立平衡 |
| burn-in | **20 ticks 纯 WT** | 到平衡后再释放；S2 可扫 10/20/50 |
| 释放 | 中心圆释放 **双性 WD** | 释放量为平衡非卵总量的 1%，半径 3；释放到 `NEW_ADULT_AGE` |
| scale | 先 10 | 扫 1/10/100；`scale=100` 相对噪声小，chasing 可能弱 |
| 时长 | **释放后 250 ticks** | 单次运行；S2 可扫 100/250/500 |
| 重复 | **R=1（单次）** | 只出热图，不做统计；不进行大规模重复 |

### 1.1 抑制驱动的生命史

- `WW`：野生型，雌雄均正常。
- `WD`：杂合驱动，雌雄均可育；D 适合度代价按 `sqrt(0.95)`。
- `W/R2`：带一个功能 WT，雌性可育；R2 无额外适合度代价。
- `DD` / `D/R2` / `R2/R2`：**雌性不育**；雄性可育（D 携带者带适合度代价）。
- 遗传张量含 R2 的生殖系/胚胎抗性生成；当前不含功能性抗性 r1。抑制与修饰的差别在雌性生育力，
  而不是继承规则。

### 1.2 关键科学边界：连续采样的退化

连续采样在 `N_s≤1`、`O_s≤1`、`S_s≤EPS` 时退化为确定性均值，**不能产生真正的局部灭绝**。因此首轮
“chasing”应理解为：

- 持续的 WT/drive 空间共存；
- 抑制前沿持续移动；
- 不是个体模型中的“随机灭绝—重殖民”chasing。

若 S1/S2 在连续采样下观察不到 chasing，应如实报负，并另行讨论是否切换到离散/个体随机（高风险，
需用户批准），不得静默改变模型语义。

### 1.3 参考脚本启示（`references/spatial_hex.py`、`spatial_hex_ui.py`）

- 两个脚本是 natal 原生 API 示例，不是 chasing 结果。
- `spatial_hex.py`：展示 native `age_structured` + hex + 生存/交配/迁移；当前仍复用本项目的
  NumPy R-S-A，不切换到 natal 产品路径。
- `spatial_hex_ui.py`：展示 native `discrete_generation` + `HomingDrive`（WT/Dr/R2/R1）+
  `R2|R2` 雌性不育 + 中心释放；可作为**未来**严格对齐非重叠世代/抗性分支的参考，但不用于当前
  age_structured tick。
- 迁移语义差异：该脚本用 `kernel_include_center=True` + `migration_rate=1.0`；当前 stencil
  去中心，`rate=1` 表示全部出境。两者不同，S1 前需明确是否保留中心权重。
- 当前最小模型：**不引入 generation mode、引入 R2（非功能抗性）、评分暂缓**。

## 2. 文件规划

### 2.1 新增

```text
hexagon_spatial_test/chasing_model/scripts/
└── chasing_test.py       # 单脚本：抑制模型、burn-in/释放、双后端运行、热图、计时

hexagon_spatial_test/chasing_model/tests/
└── test_chasing_model.py # 模型/守恒/复现性/HTML smoke 测试（后续补充）

hexagon_spatial_test/chasing_model/results/
└── chasing_test/<name>/  # summary.json；HTML 放 results/html/
```

HTML 输出：`results/html/chasing_test.html`（或 `chasing_test_<name>.html`），由 `chasing_test.py` 独立生成。

> `chasing_test.py` 不调用 `compare_stencil_demo.py` / `consistency_metrics.py` 的 HTML 与一致性面板。

### 2.2 `chasing_test.py` 主要内容（后续可拆 `chasing_model.py`）

- 6 型 homing 张量（含 R2）；优先读取缓存 `.npy`。
- `initial_state_wt(...)`：纯 WT 平衡年龄结构。
- `burn_in(...)`：只跑 WT 的 R-S-A 到平衡（不分世代）。
- `release_wd(...)`：中心释放双性 WD，默认 1% 平衡非卵总量。
- `reproduction_suppression(...)`：雌性 `[1,1,1,0,0,0]` + D 适合度；其余复用连续采样器。
- `migrate_rust(...)` / `migrate_cupy(...)`：两个 GPU 后端，拆分 H2D/compute/D2H。
- `record`：D 频率、R2 频率、WT 个体数、总非卵量（供热图）。
- `classify_outcome(...)`：后续可选，不在本轮 HTML 使用。

### 2.3 `chasing_test.py` CLI

```text
--name --ticks --arena --kernel-size --avd --rate --scale
--dc --release-radius --release-fraction --burn-in
--strategies python_based,rust_based --frame-stride
```

- `python_based` = CuPy `gpu_stencil`；`rust_based` = Rust `rust_stencil`。
- 两个后端各自产生轨迹/热图；**不做两者之间的一致性检验**。
- GPU 策略顺序执行，不做多 worker CUDA。
- 每个后端记录 wall/migration、H2D/compute/D2H，并在 HTML 中汇总。
- 单次运行；时间轴步进：`ticks < 1000` 默认 1 tick/帧，`ticks >= 1000` 默认 10 tick/帧（`--frame-stride` 可覆盖）。

### 2.4 复用、不改动

- 复用 `model_core.py`：生命周期、`homing_tensor`、内部采样器、`select_demes`、`record`。
- 复用 `migration_reference.py`：`hex_gaussian`、`build_csr`、`cpu_stochastic`、`lag_covariance`。
- 复用 `hex_plotting.py`：`render_frames`（`line_plot` 可选）。
- 不改 `compare_stencil_demo.py`、CuPy/Rust 迁移内核、CPU CSR 语义、natal 产品代码。
- 旧 `compare_strategies_v3.py` 与 C2ST 已归档到 `_archive/chasing_model/scripts/`，不再作为活动依赖。
- `chasing_test.py` 独立实现时间滑块热图；不复用一致性检验脚本、算子表、Energy/MMD 面板。

## 3. 输出与暂不做

### 3.1 当前展示：四行时间滑块 hex 热图

- 第一行：D 等位基因频率。
- 第二行：R2 等位基因频率。
- 第三行：WT 个体数量对数 `log10(1 + WW count)`。
- 第四行：总非卵种群数量对数 `log10(1 + total)`。
- 每行并排展示 `python_based` 与 `rust_based`；HTML 用同一时间轴/播放切换。
- HTML 由独立 `scripts/chasing_test.py` 生成；不复用一致性检验的 HTML/表格/热图。
- 本轮不画一致性图。

### 3.2 本轮不做

- 两个 GPU 后端之间的一致性检验（算子矩、Energy Distance、MMD²、C2ST、置换检验）。
- 与 CPU CSR 的分布对照。
- 结局分类与统计判据暂不放进本轮 HTML；后续需要时再启用共存/前沿判据。

> homing drive 的 `dc`、适合度等具体参数待用户通知后再写入。

## 4. 实施阶段

### Phase 0 — 冻结口径

- 确认本文件中的默认值与剩余开放项。
- 将最终 S1/S2 配置写入 `PLAN.md` 对应小节。

### Phase 1 — 模型层

- 当前实现集中在 `chasing_test.py`；先不跑全模型，用小型状态验证生育力、释放、burn-in、守恒。
- 后续可把模型层拆成 `chasing_model.py`。

### Phase 2 — Runner 与 S1 pilot

- `chasing_test.py` 负责运行与 HTML。
- 61×61、`k11/avd=3`、`rate=1`、burn-in=20 ticks、释放后 250 ticks、R=1、scale=10、中心释放 1%（半径 3）。
- `python_based` 与 `rust_based` 各跑一遍；生成 D/R2/WT log/总种群 log 四行热图，不做一致性检验。
- 观察边界效应、总种群稳定性与热图形态。

### Phase 3 — 正式 S1

- 单次运行生成正式热图 HTML；可选保存 `series.npz`。
- 不做 R=100 重复/统计；如需统计留到后续阶段。
- 结论写入 `EVALUATE.md` §50（追加，不改旧内容）。

### Phase 4 — S2 参数扫描

- 扫 `dc`、WD 雌性适合度代价、release 半径/释放比例、scale、burn-in、场地。
- 仍以热图为主；统计判据后续需要时再加。
- 找出 chasing 参数区域；不预设成功。

### Phase 5 — 放大与收尾

- 若 S1/S2 有信号，放大到 81×81/101×101，检查边界与性能。
- 更新 `PLAN.md` 里程碑、`DirectStencilMigrationPlan.md` 的 chasing 相关状态。
- 汇总自测与独立审查结论、残余风险。

## 5. 验证与审查

### 5.1 测试

- R2 抑制：`DD`、`D/R2`、`R2/R2` 雌性不育；`WW`、`WD`、`W/R2` 可育。
- 双性 WD 释放：位置、数量、性别正确。
- burn-in：总量与年龄结构稳定。
- 迁移：守恒、非负、无 NaN/Inf。
- 复现性：同 seed 两次运行逐位一致（两个后端分别检查）。
- 张量：6×6×6、行和=1、含 R2 维度。
- HTML smoke：四行热图帧数 >0、两个后端面板齐全、可正常打开。
- 本轮不做后端间一致性检验。

### 5.2 风险分类

- chasing 模型改变科学模型语义（新驱动、雌性不育、burn-in/释放）→ **高风险修改**。
- 需独立 evaluator 审查；主 agent 先完成自测与基本验证。
- 不触碰 natal，因此不走根 `EVALUATE.md`、不需 natal 产品全量门禁；仍运行适用的
  `pytest`、`ruff`、`py_compile`；若改 Rust 再加 `cargo fmt/clippy/check`。
- 不改 CPU CSR 语义；GPU feature 默认关闭；不 commit/push，除非用户明确要求。

### 5.3 产物

- `results/html/chasing_test.html`（或 `chasing_test_<name>.html`）：四行时间滑块 hex 热图（D/R2/WT log/total log，两个后端面板）+ 计时表。
- `results/chasing_test/summary.json`：配置、burn-in 时间、每个后端的计时与最终 D/R2/WT/总量。
- `results/homing_tensor_6type_wd_r2.npy`：6 型后代张量缓存。
- `EVALUATE.md` §50 交接；`PLAN.md` 里程碑同步。
- **不产出**一致性 JSON/算子表/Energy/MMD 热图。

## 6. 风险与开放项

1. **连续采样退化**：`N≤1` 无噪声、无灭绝；chasing 可能弱或不可见。若发生，先报负，再讨论离散/个体随机。
2. **R2 已引入、r1 未引入**：首轮是 WT/Drive/R2 的 6 基因型；论文还有功能性抗性 r1。若需要完整论文同构，再扩展 r1。
3. **边界效应**：61×61 非周期边界可能成为 WT 残余区；需观察边界与中心区域差异。
4. **scale 与噪声**：scale 太小会大量落入确定性分支；scale 太大则相对噪声小。需在 S2 扫描。
5. **参数任意性**：release/burn-in/dc/fitness 首轮默认是探索性，不是论文唯一值。
6. **性能**：61×61、250 ticks、R=1 在 Rust stencil 下预计可接受；仍需实测 H2D/compute/D2H。
7. **统计**：本轮只展示热图，不做统计判据；后续需要时再启用重复与共存/前沿统计。
8. **后端差异**：两个 GPU 后端本轮不做一致性检验，热图差异不作等价性结论。
9. **1000-tick 参数探索（step=10）**：扫了 `avd=0.1–1.0`、`rate=0.02–0.2`、`fitness=0.4–0.8`。
   - 默认 `avd=3/rate=1/fitness=0.95` 仍快速灭绝。
   - `avd=0.2/rate=0.2/fitness=0.5`（`chase_low`）：1000 ticks D≈0.61、WT≈2.4千、总量≈2.4万。
   - `avd=0.2/rate=0.05/fitness=0.4`（`chase_best`）：1000 ticks D≈0.31、WT≈3.0万、总量≈5.7万。
   - `avd=0.5/rate=0.02/fitness=0.5`：1000 ticks D≈0.26、WT≈4.6万、总量≈5.6万。
   - `avd=0.2/rate=0.05/fitness=0.5`：1000 ticks D≈0.54、WT≈9.9千、总量≈3.3万。
   - 热图在 1000 ticks 呈斑块状 D/R2 + WT 残余；比早期抑制环更接近持续空间共存，但尚未做严格 chasing 判据。

## 7. 待确认

1. homing drive 抑制型的 `dc`、适合度代价、释放时程等具体参数待用户通知；当前张量用 `drive_conversion=0.95`、germline/embryo resistance `0.05`、D 适合度 `0.95`。
2. S1 的 `scale=10`、`release radius=3 / fraction=0.01` 是否按当前默认执行；`burn-in=20`、释放后 `250 ticks`、`R=1`、1 tick/帧已确认；1000 tick 探索默认 10 tick/帧。
3. 迁移是否保留中心权重：参考脚本用 `kernel_include_center=True`，当前 stencil 去中心；`rate=1` 时两者语义不同。

> 当前已创建 `chasing_test.py`；上述参数确认后再定稿。
