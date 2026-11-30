# Chasing Model 实施计划（初步草案）

> 状态：**初步计划，未开始实现**。本文只记录 chasing 模型的实施口径、文件规划、验证与判据；不改代码、不跑实验。
>
> 范围：`recon/hex-model`。背景与总体计划见 `chasing_model/PLAN.md`；直接 stencil 迁移见
> `chasing_model/DirectStencilMigrationPlan.md`；审查交接走 `EVALUATE.md`（当前最新 §47，下一条 §48）。
> 约束以仓库根 `AGENTS.md`、`quality_checks_spec.md`、`docstring_spec.md` 为准。

## 0. 决策与定位

- **暂不做 natal 产品适配**：natal 主干仍在持续优化，本项目当前不修改 natal 产品代码，也不新增产品依赖。
- **专注 chasing model 实现**：迁移后端（方案 A、CuPy、Rust stencil）已完成并验证；本轮把工作重心转到
  抑制型驱动 + 随机空间过程 + chasing 指标。
- **chasing 的含义**：在随机、均一环境、无额外 refuge 的大场中，抑制型驱动无法彻底清除 WT，形成持续的
  空间共存/移动抑制前沿。论文的 hex 模型是确定性、无随机，不能产生 chasing；本项目是在 natal 的随机
  框架上补随机性，**不是**逐图复现论文的 chasing（论文没有 chasing 图）。

### 0.1 已锁定的首轮口径（用户确认）

| 决策项 | 结论 |
|---|---|
| 遗传模型 | **3 型最小抑制模型**：`WW / WD / DD`；DD 雌性不育，WD 雌雄可育；无功能性抗性 |
| 随机性 | **先做连续采样**：沿用现有 Beta/Gamma/Poisson/多项连续采样；暂不切换到离散/个体随机 |
| S1 场地 | **61×61** |
| 代码承载 | **新建 `scripts/run_chasing.py`**（配套 `scripts/chasing_model.py`），不改现有迁移对照 demo |

## 1. 模型口径（首轮默认值）

| 项 | 首轮默认 | 说明 |
|---|---|---|
| 空间 | 61×61 hex，`wrap=False` | 非周期边界，越界丢弃并按 `Z_s` 重归一化 |
| 迁移 | `migration_rate=0.5`，`rust_stencil` | 只用 Rust GPU stencil，不跑 CPU CSR |
| 核 | 先 `kernel_size=11 / avd=1.5` | 可切 `k7/avd1.0` 做轻量对照；S2 扫描 |
| 基因型 | `WW / WD / DD` | `WW=0`、`WD=1`、`DD=2` |
| 驱动张量 | 复用 3 型 homing 张量 | 首轮 `dc=1.0`，S2 扫 0.8；可用 natal 离线生成后缓存，不改 natal |
| 雌性生育力 | `[1, 1, 0]` | 对应 natal `fecundity_fitness[0, DD]=0`；WD 代价首轮 1.0，S2 扫 0.8/0.9 |
| 雄性生育力 | 全部为 1 | DD 雄正常可育 |
| 生存/老化 | 沿用现有 2 幼 + 5 雄 + 8 雌 | R-S-A 顺序与现有 demo 一致 |
| 初始态 | 纯 WT 平衡年龄结构 | 年龄 0 初始为 0，靠 burn-in 建立平衡 |
| burn-in | 50 ticks 纯 WT | 到平衡后再释放；S2 可扫 20/50/100 |
| 释放 | 中心圆释放 **双性 WD** | 首轮半径 3、倍数 0.5；释放到 `NEW_ADULT_AGE` |
| scale | 先 10 | 扫 1/10/100；`scale=100` 相对噪声小，chasing 可能弱 |
| 时长 | 200 ticks | 扫 100/300 |
| 重复 | R=100（先 R=20 pilot） | 正式统计结论需 R≥100 |

### 1.1 抑制驱动的生命史

- `WW`：野生型，雌雄均正常。
- `WD`：杂合驱动，雌雄均正常可育；可设雌性适合度代价 `f`（首轮 `f=1`）。
- `DD`：纯合驱动，**雌性不育**；雄性正常可育。
- 遗传张量与 homing modification 相同（杂合子生殖细胞同源定向修复拷贝驱动）；抑制与修饰的差别在
  雌性生育力，而不是继承规则。

### 1.2 关键科学边界：连续采样的退化

连续采样在 `N_s≤1`、`O_s≤1`、`S_s≤EPS` 时退化为确定性均值，**不能产生真正的局部灭绝**。因此首轮
“chasing”应理解为：

- 持续的 WT/drive 空间共存；
- 抑制前沿持续移动；
- 不是个体模型中的“随机灭绝—重殖民”chasing。

若 S1/S2 在连续采样下观察不到 chasing，应如实报负，并另行讨论是否切换到离散/个体随机（高风险，
需用户批准），不得静默改变模型语义。

## 2. 文件规划

### 2.1 新增

```text
hexagon_spatial_test/chasing_model/scripts/
├── chasing_model.py      # 抑制模型、burn-in/释放、迁移封装、记录与结局分类
└── run_chasing.py        # CLI、replicate 循环、JSON/NPZ、HTML

hexagon_spatial_test/chasing_model/tests/
└── test_chasing_model.py # 模型/指标/守恒/复现性单元测试

hexagon_spatial_test/chasing_model/results/
└── chasing/<name>/       # summary.json、series.npz、热图/曲线
```

HTML 输出：`results/html/chasing_<name>.html`。

### 2.2 `chasing_model.py` 主要内容

- `suppression_tensor(dc)`：3 型 homing 张量；优先读取缓存 `.npy`。
- `initial_state_wt(...)`：纯 WT 平衡年龄结构。
- `burn_in(...)`：只跑 WT 的 R-S-A-migration 到平衡。
- `release_wd(...)`：中心圆释放双性 WD。
- `reproduction_suppression(...)`：雌性按基因型生育力 `[1,1,0]`；其余复用现有连续采样器。
- `migrate_rust(...)`：调用 `gpu_stencil_rs.GpuStencilMigrator`，拆分 H2D/compute/D2H。
- `record_chasing(...)`：WW/WD/DD、carrier、总非卵量、per-deme 频率、suppression level。
- `classify_outcome(...)`：drive 固定 / WT 固定 / 持续共存 / 灭绝 / 抑制。

### 2.3 `run_chasing.py` CLI（草案）

```text
--name --reps --ticks --arena --kernel-size --avd --scale
--dc --wd-cost --release-radius --release-multiple --burn-in
--sweep s1|s2 --seeds ...
```

- 只用 `rust_stencil`；GPU 策略顺序执行，不做多 worker CUDA。
- 每个 replicate 记录 wall/migration、H2D/compute/D2H。
- 支持单配置 S1 与参数网格 S2。

### 2.4 复用、不改动

- 复用 `model_core.py`：生命周期、`homing_tensor`、内部采样器、`select_demes`、`record`。
- 复用 `migration_reference.py`：`hex_gaussian`、`build_csr`、`cpu_stochastic`、`lag_covariance`。
- 复用 `hex_plotting.py`：`render_frames`、`line_plot`。
- 不改 `compare_stencil_demo.py`、CuPy/Rust 迁移内核、CPU CSR 语义、natal 产品代码。
- 旧 `compare_strategies_v3.py` 与 C2ST 已归档到 `_archive/chasing_model/scripts/`，不再作为活动依赖。

## 3. 指标与判据

### 3.1 全局指标

- WW/WD/DD 频率；carrier 频率（`WD+DD`）。
- 总非卵种群量；suppression level `1 − N(t)/N_baseline`。
- 结局分类：drive 固定 / WT 固定 / 持续共存 / 灭绝 / 抑制。

### 3.2 空间指标

- per-deme WT/carrier 频率。
- 覆盖率：WT 低于阈值（如 0.1/0.5/0.9）的 deme 数。
- 抑制前沿半径：WT 频率低于 0.5 的最大半径（抑制驱动按“WT<50%”定义）。
- 前沿速度：去除瞬态后的半径-时间斜率。
- 滞后 WT 带：前沿前后径向剖面上的 WT 频率形态。

### 3.3 时间与重复

- T50/T90：达到 50%/90% 抑制或覆盖的 tick。
- 共存时长：WT 与 carrier 同时高于 `ε` 的连续 tick 数。
- R 个 replicate 的均值 ± SD/95% CI；结局分类计数。

### 3.4 S1 成功/失败判据（沿用 `PLAN.md` §3）

成功：

1. burn-in 后 WT 与 driver/carrier 频率均 `> ε` 且持续 `≥ N_coexist`（默认 100）tick；
2. 抑制前沿半径随时间持续增长；
3. 未全局固定，也未灭绝。

失败：

1. 前沿连续 `N_stall`（默认 100）tick 不增；
2. WT 只在驱动后方均匀残留、无滞后带；
3. 固定或灭绝。

> `ε`、`N_coexist`、`N_stall` 在实现前写入配置；不得看到结果后再改阈值。

## 4. 实施阶段

### Phase 0 — 冻结口径

- 确认本文件中的默认值与剩余开放项。
- 将最终 S1/S2 配置写入 `PLAN.md` 对应小节。

### Phase 1 — 模型层

- 新增 `chasing_model.py` 与单元测试。
- 先不跑全模型；用小型状态验证生育力、释放、burn-in、守恒、指标。

### Phase 2 — Runner 与 S1 pilot

- 新增 `run_chasing.py`。
- 61×61、R=20、200 ticks、scale=10、dc=1.0、burn-in=50、release r=3/m=0.5。
- 检查是否出现持续共存/移动前沿；观察边界效应与总种群稳定性。

### Phase 3 — 正式 S1

- 根据 pilot 调整 release/burn-in/scale。
- R=100 正式统计；输出 JSON/NPZ/HTML。
- 结论写入 `EVALUATE.md` §48（追加，不改旧内容）。

### Phase 4 — S2 参数扫描

- 扫 `dc`、WD 雌性适合度代价、release 半径/倍数、`kernel/avd`、scale、burn-in、场地。
- 输出结局分类、共存时长、前沿速度、T50/T90。
- 找出 chasing 参数区域；不预设成功。

### Phase 5 — 放大与收尾

- 若 S1/S2 有信号，放大到 81×81/101×101，检查边界与性能。
- 更新 `PLAN.md` 里程碑、`DirectStencilMigrationPlan.md` 的 chasing 相关状态。
- 汇总自测与独立审查结论、残余风险。

## 5. 验证与审查

### 5.1 测试

- DD 雌性不育：只有 DD 雌 + 雄时不产卵；WW/WD 正常。
- 双性 WD 释放：位置、数量、性别正确。
- burn-in：总量与年龄结构稳定。
- 迁移：守恒、非负、无 NaN/Inf。
- 指标：suppression level、front、coexistence、outcome 分类。
- 复现性：同 seed 两次 `rust_stencil` 逐位一致。
- 张量：行和=1、无抗性维度、合理对称性。

### 5.2 风险分类

- chasing 模型改变科学模型语义（新驱动、雌性不育、burn-in/释放）→ **高风险修改**。
- 需独立 evaluator 审查；主 agent 先完成自测与基本验证。
- 不触碰 natal，因此不走根 `EVALUATE.md`、不需 natal 产品全量门禁；仍运行适用的
  `pytest`、`ruff`、`py_compile`；若改 Rust 再加 `cargo fmt/clippy/check`。
- 不改 CPU CSR 语义；GPU feature 默认关闭；不 commit/push，除非用户明确要求。

### 5.3 产物

- `results/chasing/<name>/summary.json`、`series.npz`、热图/曲线。
- `results/html/chasing_<name>.html`（中文；时间滑块、selected-deme 曲线、结局/指标表）。
- `EVALUATE.md` §48 交接；`PLAN.md` 里程碑同步。

## 6. 风险与开放项

1. **连续采样退化**：`N≤1` 无噪声、无灭绝；chasing 可能弱或不可见。若发生，先报负，再讨论离散/个体随机。
2. **3 型 vs 5 型**：首轮 3 型不含抗性；论文抑制驱动有 5 型。若需要论文同构，需另立扩展。
3. **边界效应**：61×61 非周期边界可能成为 WT 残余区；需观察边界与中心区域差异。
4. **scale 与噪声**：scale 太小会大量落入确定性分支；scale 太大则相对噪声小。需在 S2 扫描。
5. **参数任意性**：release/burn-in/dc/fitness 首轮默认是探索性，不是论文唯一值。
6. **性能**：61×61、200 ticks、R=100 在 Rust stencil 下预计可接受；仍需实测 H2D/compute/D2H。
7. **统计**：正式结论需 R≥100；单次或小 R 只作探索，不能声称“无差异”或“等价”。

## 7. 仍需确认的两点

1. S1 首轮用 `k11/avd1.5`（默认）还是更轻的 `k7/avd1.0`？
2. 是否接受首轮 `scale=10`、`burn-in=50`、`release radius=3 / multiple=0.5`、`200 ticks / R=100（pilot R=20）`？

> 以上确认后再进入实现；当前只创建本计划文件，不改其他文件。
