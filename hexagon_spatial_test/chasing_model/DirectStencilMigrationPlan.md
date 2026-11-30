# 直接 stencil 随机迁移（方案 A）执行计划

> 状态：**方案 A 已选定**（用户决策）；**Stage 1 算子级 NumPy 原型已完成**（逐边 counter RNG）；
> **NumPy CPU 全模型 demo 已产出**；**Python GPU stencil 已改为 CuPy RawKernel**；
> **Rust GPU stencil（ctypes cdylib）已实现并完成 small/large 验证**；torch 版保留为 reference；
> 当前 HTML 只展示 `cpu / gpu_stencil(CuPy) / rust_stencil`；
> **一致性评估已从 C2ST 替换为算子级矩 + Energy Distance/MMD**；natal 产品化未做。
> 本轮冻结：迁移率 `rate=0.5`；对照目标是 **CPU CSR**；GPU FFT 近似线（M0/M1/M2）暂停。
> 原型顺序：**NumPy 语义原型 → 独立 GPU 原型（3A，不接产品）→ 全模型小规模 → 最后接入 natal 产品**。
> 关联：`RandomnessRealization.md` 附录 E（问题分析与 A/B 对比）、`PLAN.md`（chasing 总体计划）、M4 模板压缩设计。
> 范围：`recon/hex-model`。原型在复现脚本/独立 harness；产品化属高风险（根 `EVALUATE.md` + 全量门禁 + 独立复核）。

## 导读：项目背景与数学模型（给新读者/其他 AI）

> 这一节是“最小完整背景”，只解释项目在做什么、模型是什么、为什么要直接 stencil。后文 §1–§16
> 是实现细节、验证矩阵和性能分析。

### B1. 项目目标

本项目在 `recon/hex-model` 分支上，用 **natal-core** 的六边形（hex）空间、年龄结构种群框架，
研究 **基因驱动在空间中的传播**。当前分两条线：

1. **迁移算子线**（本文件主线）：在随机空间模型中，用 **直接 stencil（方案 A）** 替代完整 CSR，
   在保持 CPU CSR 随机语义的前提下，把内存从 `O(n·κ²)` 降到 `O(n+κ²)`，并实现 NumPy CPU /
   PyTorch GPU / Rust GPU 原型。
2. **chasing 线**（后续）：在随机、均一环境的较大场域中，用 **抑制型驱动** 观察 drive 与 WT
   的持续空间共存/移动波前（chasing）。当前 small/large demo 仍是 **修改型驱动**，只用于迁移后端
   对照，不是 chasing 结果。

**重要**：论文的 hex 模型是确定性、连续计数、无随机性的；论文自己指出这无法刻画 chasing。
本项目是在 natal 上补随机性并研究 chasing，**不是**逐图复现论文的 chasing（论文没有 chasing 图）。

### B2. 空间、生命周期与随机性

- **空间**：六边形网格，矩形 `rows × cols`，共 `n = rows·cols` 个 deme；当前 demo **非周期边界**
  （`wrap=False`），越界目的地丢弃，剩余核权重重新归一化。
- **生命周期**：一个 tick = 一周；固定顺序 **R（繁殖）→ S（密度调节/存活）→ A（老化）→ migration**。
  迁移发生在 tick 末尾。
- **年龄结构**：2 个幼期 + 5 个雄成虫期 + 8 个雌成虫期（共享 10 个年龄槽，雄龄后段零填充）。
- **遗传**：迁移 demo 用 3 型最小模型 `WT|WT`、`WT|Drive`、`Drive|Drive`（无 resistance）；
  chasing 目标需要抑制型驱动（DD 雌性不育、WD 雌性可育；释放双性 WD），目前尚未在该 demo 实现。
- **随机性**：当前用连续采样（Poisson 产卵、二项/多项存活与性别、Beta/Dirichlet 迁移），
  不是离散 Wright–Fisher；固定 seed 可复现。连续采样在 `N<=1`、`O<=1` 等分支会退化为确定性均值。
- **环境**：当前/计划中的 chasing 设定为**均一环境，无额外避难所**；WT 残余只能由低密度/随机过程
  自然产生。

### B3. CPU CSR 的随机迁移语义（golden reference）

记源 deme 的计数为 `N_s`，迁移率 `ρ`（本轮 `ρ=0.5`）。核去中心后为 `K'(u)`，只依赖位移 `u`；
源 `s` 的有效位移集合为 `valid(s)`，`Z_s = Σ_{u∈valid(s)} K'(u)`，归一化权重
`w_{s,d} = K'(d-s)/Z_s`。

**出境量**（连续二项/Beta）：

```text
O_s = N_s · B_s,   B_s ~ Beta(ρ(N_s-1), (1-ρ)(N_s-1))
```

`N_s <= 1` 时直接取 `O_s = ρ·N_s`。

**目的地分配**（连续多项/Dirichlet）：

```text
G_{s,d} ~ Gamma(w_{s,d}·(O_s-1), 1)
S_s = Σ_d G_{s,d}
X_{s,d} = O_s · G_{s,d} / S_s
```

`O_s <= 1` 或 `S_s <= EPS` 时退化为确定性 `X_{s,d}=O_s·w_{s,d}`。

**合成**：

```text
Y_d = (N_d - O_d) + Σ_{s≠d} X_{s,d}
```

逐源守恒 `Σ_d X_{s,d}=O_s`，全局守恒 `Σ_d Y_d=Σ_d N_s`。CPU CSR 按源、按 CSR 行顺序消耗
一个 NumPy RNG 流；这是当前分布对照的 golden（目前是 NumPy 镜像，尚未与 natal Rust CPU CSR
做交叉核对，见 §13.8）。

### B4. 直接 stencil（方案 A）做什么

完整 CSR 为每个源保存 `κ²-1` 条边，内存 `O(n·κ²)`。直接 stencil 不保存 CSR，只保存 `κ×κ`
核模板，用 **逐边 counter-based RNG + 两遍重算**：

- **Pass 1（逐源）**：抽 `O_s`；遍历模板 offset，抽每条边的 `G_{s,d}`，累加 `S_s`；只保存
  `O_s/S_s/Z_s`（各 `O(n)`），不保存逐边量。
- **Pass 2（逐目的地）**：从目的地反推源，按固定 offset 顺序用**同一逐边 key** 重放 `G_{s,d}`，
  计算 `X_{s,d}=O_s·G_{s,d}/S_s` 并求和；无 atomics，固定求和顺序。
- **RNG**：Philox4x32-10；key 区分 `outbound_A`/`outbound_B`/`gamma`；edge key 区分
  `(seed, tick, plane, source, destination)`；同 key 可重放。
- **内存/时间**：内存 `O(n+κ²)`；时间仍是 `O(n·κ²)`，约 2× Gamma 抽样；省的是内存，不是把时间
  降到 `O(n log n)`（那是 route A FFT，仅确定性）。

### B5. 当前实现与对照

| 后端 | 语言/设备 | 精度 | 说明 |
|---|---|---|---|
| `cpu` | NumPy CPU | f64 | natal CPU CSR 的 NumPy 镜像 |
| `stencil` | NumPy CPU | f64 | 方案 A 直接 stencil |
| `gpu_stencil` | PyTorch CUDA | f32 | Python 层原型，逐 offset/batch 张量操作 |
| `rust_stencil` | Rust CUDA cdylib | f32 | 独立 crate + ctypes；两 kernel/ tick，per-thread offset |

small：15²/k7/avd0.8、100 ticks、R=50；large：31²/k11/avd1.5、100 ticks、R=3。
对照指标：per-deme 均值、方差比、lag 平均协方差、总量 mean/std、负值、守恒、同 seed 可复现；
全模型看覆盖/前沿/总量/选定 deme 曲线。详细检验矩阵见 §13，Rust 结果见 §14.10，C2ST 问题与改进
见 §16。

### B6. 阅读顺序建议

1. 想理解模型：先读 B1–B3；
2. 想理解 stencil 算法：读 B4 + §3；
3. 想理解验证：读 §13；
4. 想看当前结果/性能：读 §14.10、§15；
5. 想改进 C2ST：读 §16。

## 0. 决策摘要（2026-11 更新）

- **问题**：完整 CSR（以及随机路径的 forward scratch + reverse CSR）内存为 $O(n\kappa^2)$；当平面 deme 数
  $n$ 和核边长 $\kappa$ 都很大时不可承受。
- **选择**：**直接 stencil + 方案 A**（逐边 counter-based RNG + 两遍重算）；放弃方案 B（分块 stencil +
  有界 scratch）。
- **目标语义**：与 CPU CSR **相同的随机模型**（源端 Beta 出境 + 目的地 Dirichlet 分配）；内存
  $O(n+\kappa^2)$；无原子加；固定种子可复现；代价约 2× Gamma 抽样。
- **rate**：本轮起测试与后续 chasing 一律使用 `migration_rate=0.5`；`rate=1.0` 只保留为历史对照或显式指定。
- **精度/对照**：与 **CPU CSR** 比较分布；GPU FFT 近似路径（M0/M1/M2）不再是本计划的对照物。
- **可复现性目标**：
  - 同一实现、同一设备、同一 seed：**逐位一致**（依靠 counter RNG、固定求和顺序、无原子加）；
  - CPU CSR vs 直接 stencil（RNG 流/求和顺序不同）、CPU vs GPU（f64 vs f32、设备/编译差异）：**分布一致**，
    不要求逐位。
- **原型顺序**：先做 NumPy 语义原型（使用与后续 GPU 一致的 RNG 设计），再独立 GPU 原型；**接入 natal
  产品是最后一步**，之前不改产品公开 API。

## 1. 背景：为什么不用完整 CSR，也不用 FFT

- 一个平面有 $n$ 个 deme（如 $N\times N$ 网格时 $n=N^2$）。源 $s$ 到目的地 $d$ 的有效位移集合为
  $\mathrm{valid}(s)$；核边长记作 $\kappa$（奇数），去中心核 $K'(u)$ 只依赖位移 $u=d-s$。
- 归一化权重 $w_{s,d}=K'(d-s)/Z_s$，其中 $Z_s=\sum_{u\in\mathrm{valid}(s)}K'(u)$ 是有效权重和。内部源有
  $r_s=\kappa^2-1$ 个有效目的地，边界更少；CSR 非零边总数 $\mathrm{nnz}=\sum_s r_s=O(n\kappa^2)$。
- FFT（route A）把确定性迁移降到 $O(n\log n)$，但它**无法承载逐边随机**（见
  `RandomnessRealization.md` §3）。直接 stencil 保留精确随机语义，只用 $O(\kappa^2)$ 的核模板，不保存
  完整 CSR。

## 2. 随机语义（与 CPU CSR 一致）

沿用 `RandomnessRealization.md` §2 的 natal 连续采样；本轮固定 `rate = rho = 0.5`。

**出境量**：对源 $s$（计数 $N_s$，迁移率 $\rho$），

$$
O_s=N_s B_s,\qquad
B_s\sim\mathrm{Beta}\big(\rho(N_s-1),(1-\rho)(N_s-1)\big),
$$

即与 $\mathrm{Binomial}(N_s,\rho)$ 同均值、同方差的连续版本；$N_s\le 1$ 时取 $O_s=\rho N_s$。保留量
$R_s=N_s-O_s$。

**目的地分配**：对源 $s$ 的每个有效目的地 $d$，

$$
\alpha_{s,d}=w_{s,d}(O_s-1),\qquad
G_{s,d}\sim\mathrm{Gamma}(\alpha_{s,d},1),\qquad
S_s=\sum_d G_{s,d},\qquad
X_{s,d}=O_s\frac{G_{s,d}}{S_s}.
$$

若 $O_s\le 1$，退化为确定性 $X_{s,d}=O_s w_{s,d}$。

**合成**：

$$
Y_d=(N_d-O_d)+\sum_{s\ne d}X_{s,d}.
$$

逐源守恒 $\sum_d X_{s,d}=O_s$，全局守恒 $\sum_d Y_d=\sum_d N_d$。

## 3. 方案 A：逐边 RNG + 两遍重算

核心：**不保存逐边量**，用可重放的逐边随机数在两遍中重新生成同一个 $G_{s,d}$。

### 3.1 Pass 1（逐源，算 $S_s$）

对每个源 $s$：

1. 抽 $O_s$（用键 `(seed, tick, s, outbound)`）。
2. 按模板遍历有效位移 $u$，目的地 $d=s+u$；抽 $G_{s,d}$（键 `(seed, tick, s, d, gamma)`），累加得到
   $S_s$。
3. **只保存** $O_s$、$S_s$、$Z_s$（各 $O(n)$）；不保存 $G_{s,d}$。

### 3.2 Pass 2（逐目的地 gather，重算并求和）

对每个目的地 $d$：

1. 取保留量 $N_d-O_d$。
2. 按模板（反向）遍历偏移 $u$，源 $s=d-u$；若该位移有效，则用**同一个逐边键**
   `(seed, tick, s, d, gamma)` 重新抽 $G_{s,d}$。
3. 计算 $X_{s,d}=O_sG_{s,d}/S_s$（若 $O_s\le 1$，用确定性 $O_s w_{s,d}$），按**固定偏移顺序**累加。
4. 写出 $Y_d$。

固定求和顺序 ⇒ 无原子加、固定种子可复现。

### 3.3 RNG 设计（Philox + Marsaglia–Tsang）

- **Philox4x32-10 是 counter-based RNG（计数器随机数发生器）**：给定 key（种子）与 counter（计数器），
  直接哈希出 4 个 32-bit 均匀数；它不依赖“顺序消耗”的内部状态。因此同一 `(seed, tick, s, d, role)`
  在任何线程、任何遍次都能重放出同一随机数。现有 natal GPU 代码
  `rust/src/gpu/kernels.rs` 已有该实现（`RNG_SOURCE`/`RngState`）。
- **Marsaglia–Tsang 是 Gamma 采样算法**：shape ≥ 1 时用正态/拒绝采样，shape < 1 时做 boost；它会消耗
  **不定长**的均匀数。因为每条边有自己独立的 RNG 状态，Pass 1 与 Pass 2 从同一 `(key, counter)` 初始化，
  变长消耗不影响重放。
- **key/site 约定**：
  - `outbound` 与 `gamma` 使用不同 role/site，避免相关；
  - Pass 1 与 Pass 2 的 `G_{s,d}` 必须使用**完全相同**的 key/site/tick/edge；
  - 同一 tick 内不同源的 O_s 与 G 不能共享同一 RNG 流。
- **edge id / counter 位宽**：edge id 是每个 `(tick, plane, s, d, role)` 的唯一键。现有设备 `RngState`
  用 32-bit `cell` + 32-bit draw counter（最多约 4.29e9 条边）；当前 playground 远低于此，但大网格产品化
  会碰撞。**建议原型就用 64-bit edge id + 64-bit draw counter**，接入 Philox 的 128-bit counter
  （c0,c1=edge id，c2,c3=draw counter）；32-bit 只作小网格调试。这样不需要后续重新设计 key。
- **同 seed 逐位一致的条件**：同一实现、同一设备、同一编译/内核、固定求和顺序、无原子加、无
  `atomicAdd`/不确定 reduction。跨 CPU/GPU、跨设备或不同编译选项时只要求分布一致。
- **无原子加的保证**：Pass 2 每个目的地由一个线程（或固定顺序的 reduction）写出；Pass 1 每个源一个
  线程写自己的 `O_s/S_s`。不使用 scatter 原子加，因此相同 seed 的 GPU 运行可以做到逐位一致（在上述
  条件下）。

### 3.4 边界与模板

- 内部模板：$\kappa^2-1$ 个偏移与权重；边界源只需少量边界模板（数量约 $O(R^2)$，$R=(\kappa-1)/2$ 为
  核半径）。
- 有效性与 $Z_s$：Pass 2 由源位置 $s=d-u$ 判断位移是否有效，并用 $Z_s$（$O(n)$ 预存或按位置算）归一化
  $w_{s,d}=K'(u)/Z_s$。
- **不需要 reverse CSR**：gather 时枚举模板偏移即可。
- 可复用 `hexagon_spatial_test/_archive/repro/m4_template_build.py` 的 `analytic_templates`（已归档）；
  先验证其 offset/权重与 CSR 一致，再用于 Pass 1。

## 4. 数据布局与复杂度

- 每平面状态：$O(n)$；$O_s,S_s,Z_s$：各 $O(n)$；核/模板：$O(\kappa^2 + R^2)$；输出 $O(n)$。
- 总计 **$O(n+\kappa^2)$ 每平面**；无 CSR、无 forward scratch、无 reverse CSR、无原子加。
- 时间：每平面每 tick $O(n\kappa^2)$（Pass 1 抽 $n\kappa^2$ 个 Gamma，Pass 2 再抽一遍并求和）；约
  **2× Gamma 抽样**。
- 对比：CSR 随机也是 $O(n\kappa^2)$ 时间，但内存 $O(n\kappa^2)$；FFT 是 $O(n\log n)$ 时间但仅确定性。

## 5. 原型与验证顺序

### 5.0 Playground（与既有 demo 一致）

- 沿用此前 M0/M1/M2 测试的同一 playground：
  - `small`: 15² / kernel 7 / avd 0.8；
  - `large`: 31² / kernel 11 / avd 1.5；
  - `rate=0.5`；100 ticks；同一初始态/中心释放；无 chasing。
- **三型最小模型**：沿用现有 v3 demo 的 3 个合子类型 `WT|WT, WT|Drive, Drive|Drive`
  （两个等位基因 WT/Drive，无 resistance），不是新模型；5 型/chasing 留到后续。
- **demo 策略**：CPU CSR vs **stencil**。把此前 demo 中的非 CSR 策略（M0/M1/M2）替换为 stencil；
  CPU CSR 继续作为参考；M1 等不再展示。
- **展示要求不变**：整 grid 时间滑块热图、沿线 4 deme 的 drive/non-egg/juvenile mean±SD、
  coverage/front/T50、计时表；HTML 放 `results/html/`。
- 样本量：demo 用 R=100（small）/ R=50（large）；若 stencil 原型过慢，可先降低并记录，但不改变
  playground 配置。

### 5.1 Stage 1 — NumPy 语义原型（先做）

- 新脚本 `direct_stencil_operator.py`（复现目录；暂不接产品）。
- 先做**完整 kernel + 边界判断**版本（不做模板优化），实现 Pass 1/Pass 2；逐边 RNG 使用与后续 GPU
  一致的 **Philox4x32-10 key 结构**，Gamma 用 **Marsaglia–Tsang**（与后续 GPU 原型一致）。
- 场景：`rate=0.5`；15²/k7/avd0.8、31²/k11/avd1.5；单平面；R=100–300。
- 对照：CPU CSR 随机迁移（`scripts/migration_reference.py` / `scripts/model_core.py` 的 `cpu_migrate`）。
- 指标：per-deme 均值、方差比、lag 平均协方差、总种群 mean/std、负值比例、逐源守恒；
  - 同 seed 两次运行逐位一致；
  - Pass 1/Pass 2 的 `G_{s,d}` 重放一致（可在原型中直接断言）；
  - 与 CPU CSR 只比分布，不比逐位。
- 产物：JSON + 简短对照表；`EVALUATE.md` 交接。

### 5.2 Stage 2 — 模板、边界与内存/时间

- 接入 `analytic_templates`，验证：
  - 每个源的 offset 集合/权重与 CSR 一致；
  - `Z_s` 与模板归一化一致；
  - Pass 2 结果与“完整 kernel 版本”逐位一致。
- 内存：`O_s/S_s/Z_s/type_of`、模板 bytes；对比 CSR 的 `nnz` 内存与随机 CSR 的 forward scratch。
- 时间：Pass 1/Pass 2/total、Gamma 次数；对比 CPU CSR；给出 n×κ 阶梯（15²/k7、31²/k11、60²/k11、
  120²/k21、300²/k21/51 等）。
- 目标不是预设“通过/失败”，而是量化直接 stencil 与全 CSR 的差异与优化空间。

### 5.3 Stage 3 — 独立 GPU 原型（3A，不接产品）

- **承载方式：与 M2 GPU 原型一致**——在 `chasing_model/` 下写独立 Python/torch 脚本，用
  `/opt/conda/bin/python` 运行；不接 natal 公共 API/会话，不改默认路径。
- 在 torch 中实现 Philox4x32-10 + Marsaglia–Tsang；先在 f64 小网格验证语义，再用 f32 测性能/分布。
- 精度：GPU 硬件支持 f64；现有 natal 随机 GPU 内核是 f32。原型以 **f32 为主**（与未来产品一致），
  f64 用于语义/同实现逐位检查；CPU CSR（f64）与 GPU f32 只比分布。
- 验证：
  - 同 seed 两次 GPU 运行逐位一致（f32 同实现/同设备；hash 输出）；
  - 无原子加、固定 offset 顺序；
  - GPU vs CPU CSR 的分布差异（均值/方差/lag 协方差/总量/负值）；
  - f64 原型与 f32 原型的差异，用于估计 f32 容差。
- 产物：独立 GPU 原型结果 JSON + 内存/时间表；不改产品代码。

### 5.4 Stage 4 — 全模型 playground 对照

- 在 5.0 的同一 playground（small/large、3 型、rate=0.5、100 ticks）上，用 NumPy stencil 原型
  （或独立 GPU 原型的全模型入口）与 CPU CSR 比较：
  - 覆盖曲线、前沿半径、T50、总量；
  - 沿线 4 deme 的 drive/non-egg/juvenile mean±SD；
  - C2ST（R 足够大时；小 R 的单次 split 不作结论）；
  - 内存/时间。
- 本阶段不追求 chasing S1/S2；先看 stencil 与 full CSR 的差异。
- 只有确认差异与收益后，才讨论产品化。

### 5.5 Stage 5 — 接入 natal 产品（最后一步，高风险）

- 默认关闭、显式 opt-in；不改变 CPU CSR 语义；`phase0` bit-identical。
- 根 `EVALUATE.md`、中英文档、stub、双构建门禁、`cargo test`（含 gpu）、`pytest/ruff/pyright`、独立复核。

## 6. 与现有实现/文档的关系

- CPU 精确参考：`rust/src/kernels/spatial.rs` 的 `migrate_csr_stochastic_rngs`
  （`sample_outbound` + `distribute_csr_outbound`）。
- 现有 GPU 随机 CSR：`rust/src/gpu/executor.rs` 的 `migrate_tick_stochastic`
  （forward scratch + reverse CSR，无 atomics），受 `MAX_CSR_ROW` 与内存限制。
- route A FFT：`rust/src/gpu/fft_migrate.rs`，确定性；随机近似 M1–M4 见
  `RandomnessRealization.md` §4（**本计划暂停该近似线，除历史对照外不再扩展**）。
- 模板压缩：`hexagon_spatial_test/_archive/repro/m4_template_build.py`（确定性，已归档），可复用。
- 现有直接 stencil 分析：`RandomnessRealization.md` 附录 E。

## 7. 风险与未决

1. **2× Gamma 抽样**：Gamma 较贵；需要基准测试确认可接受；直接 stencil 的收益是内存，不保证时间。
2. **counter-based Gamma / key 空间**：逐边独立 RNG 可重放，但 64-bit/128-bit edge id 的产品化设计需确认。
3. **逐位 vs 分布**：同实现同设备可逐位；CPU CSR vs stencil、CPU vs GPU、跨设备只比分布。
4. **f32 精度**：GPU 随机路径 f32 与 CPU f64 的 Gamma 差异；需明确容差。
5. **性能常数**：gather 访存不连续；小 κ 可能不如 CSR；大 κ/大 n 时主要看内存是否可行。
6. **产品化**：最后一步，需默认关闭、文档、双构建门禁、`phase0` bit-identical、独立复核。
7. **不设“成功阈值”**：本轮以观察差异、量化内存/时间/分布为目标；是否产品化在 Stage 4 后决定。

## 8. 观察与验证清单（不预设通过/失败）

> 具体的分层检验矩阵、注入随机数对拍、统计口径、边界分支和待补项见 **§13**。

1. **语义**：CPU CSR vs 直接 stencil（rate=0.5）的 per-deme 均值、方差比、lag 平均协方差、总种群
   mean/std、负值比例；报告 MC 误差与样本量。
2. **复现**：同 seed 两次直接 stencil（同实现/设备）逐位一致；Pass 1/Pass 2 的 `G_{s,d}` 重放一致；
   输出 hash/逐位比较。
3. **模板/边界**：offset/权重与 CSR 一致；边界源、`O_s<=1`、`S_s<=EPS`、空行等分支。
4. **内存**：每平面实际 bytes（状态、O/S/Z、模板、输出）与 CSR/forward scratch 对比。
5. **时间**：Pass 1/Pass 2/总时间、Gamma 次数；对比 CPU CSR；给出 n×κ 阶梯与外推。
6. **全模型**：覆盖/前沿/T50/共存/固定概率的差异；R 足够大时再用 C2ST/等价检验。
7. **GPU 原型**：f32/f64、同 seed 逐位、CPU vs GPU 分布；无原子加；显存与每 tick 时间。

## 9. 里程碑

- [x] 方案 A 选定（放弃 B）。
- [x] Stage 1：NumPy 语义原型（Philox + Gamma，完整 kernel 版本）。
- [~] Stage 2：模板/边界验证 + 内存/时间阶梯（NumPy 算子级已测；全阶梯/Rust 公平计时待补）。
- [~] Stage 3：GPU stencil 原型（3A，不接产品）：CuPy RawKernel 与 Rust ctypes cdylib 均已接入；torch 版保留 reference；独立 operator 脚本/更细性能阶梯部分完成。
- [~] Stage 4：全模型小规模差异评估（当前 HTML：CPU CSR / CuPy gpu_stencil / Rust rust_stencil；small R=50、large R=3；CPU NumPy stencil 因耗时不再展示）。
- [ ] Stage 5（可选，最后）：接入 natal 产品（高风险）。

### 9.1 本轮产物（2026-11，NumPy CPU）

- `scripts/direct_stencil_migration.py`：Philox4x32-10 + Marsaglia–Tsang、两遍 offset-loop；
  `stencil_migrate_planes` 为逐边 counter RNG 路径；不再提供 NumPy Generator 的 fast 取巧路径。
- `scripts/direct_stencil_operator.py`：NumPy CPU CSR vs stencil 算子级对拍（分布指标、逐源守恒、
  同 seed 逐位、Gamma 重放）；`results/direct_stencil_operator.json`。
- `scripts/compare_stencil_demo.py`：复用 v3 生命周期与三型最小模型，仅替换 migration backend；
  `results/stencil_demo/{small,large}/` 与 `results/html/compare_stencil_demo_*.html`。
- 当前结论（自测，待独立复核）：算子级 small/large 的均值、方差比、lag 协方差在 MC 误差内；
  同实现同 seed 逐位一致。全模型 small/large 在 100 tick 均固定，CPU CSR、NumPy stencil、GPU stencil
  的覆盖/前沿/总量差异很小。small R=50 的 C2ST：CPU vs NumPy stencil AUC=0.614（置换 p=0.0476，
  处于 20 次置换的下限）；CPU vs GPU stencil AUC=0.575（p=0.381）、NumPy vs GPU stencil AUC=0.497
  （p=0.333），未见显著可分。large R=3 不做 C2ST。
- **C2ST 口径**：`R < 30` 时跳过，因为 self-split 的 AUC 在 5–15 对样本下主要由抽样噪声主导
  （R=10 时 5 vs 5 的 AUC 零分布 SD≈0.19，AUC=0.28 完全不罕见）。
- 残余：CPU golden 目前是 NumPy 镜像，尚未与 natal Rust CPU CSR 做一次分布交叉核对；Rust/GPU
  公平计时、模板压缩全阶梯、内存账本、chasing S1/S2 未做。

## 10. 已确认与待确认

已确认（本轮）：

- `rate=0.5`；对照 CPU CSR；GPU FFT 近似线暂停。
- 先 NumPy 语义原型；再独立 GPU 原型；产品接入最后。
- 目标为分布一致；同实现同种子应逐位一致；直接 stencil **无原子加**，不存在原子加导致的同 seed
  不可复现问题。
- RNG 方向：Philox4x32-10 counter-based + Marsaglia–Tsang Gamma；逐边 key。

已确认（补充）：

- Playground 与此前 M0/M1/M2 demo 完全一致：small 15²/k7/avd0.8、large 31²/k11/avd1.5、3 型最小模型、
  rate=0.5、100 ticks、同一初始/释放；demo 只把非 CSR 策略替换为 stencil。
- 独立 GPU 原型承载方式与 M2 原型一致：`chasing_model/` 下独立 Python/torch 脚本，用
  `/opt/conda/bin/python`，不接 natal 产品。
- Gamma 用 Marsaglia–Tsang。
- edge id/counter：原型即用 64-bit edge id + 64-bit draw counter；32-bit 只作小网格调试。
- 精度：f32 为主（与现有 GPU 随机路径一致），f64 用于语义与同实现检查；CPU CSR(f64) vs GPU(f32)
  只比分布。
- 先 3 型最小模型完成 playground 对照；不追求 chasing，5 型留到后续。

待确认（实现前只剩）：

1. 独立 GPU 原型的 torch 实现细节：Philox + Marsaglia–Tsang（含拒绝采样）在 torch 中的可行性与
   性能；若过慢，只用于语义/小网格，性能另行优化。
2. demo 的 R：计划 small R=100、large R=50；若 stencil 原型耗时过高，可先降低并记录。
3. f64 GPU 原型是否必须（用于语义检查）；若只做 f32，需在报告中声明。

## 11. CSR vs stencil 时间差异分析（NumPy CPU 原型）

### 11.1 计时口径

- **每个 replicate 单独计时**：`wall` 从该 replicate 的初始态开始，到最后一个 tick 记录结束；
  `migration` 是该 replicate 内所有 migration 调用之和。报告 mean 与 min–max，不再把多个 jobs 的
  时间相加，也不除以 jobs。
- `migration` 是 `wall` 的子集；当前 small/large 的 migration 占 wall 约 98%–99.9%，
  因为生命周期与记录开销相对迁移很小。

### 11.2 实测（exact stencil，rate=0.5，100 ticks）

| 配置 | R | CPU wall / migration（s/rep） | stencil wall / migration（s/rep） | migration 倍数 |
|---|---|---|---|---|
| small 15²/k7/avd0.8 | 30 | 2.474 / 2.421 | 26.239 / 26.171 | ~10.8× |
| large 31²/k11/avd1.5 | 3 | 21.610 / 21.436 | 337.931 / 337.760 | ~15.8× |

### 11.3 复杂度

- 两者每 tick 都是 **O(n·κ²)**：CSR 逐边处理 `nnz ≈ n·κ²` 条边；stencil 每个源遍历 `κ²−1` 个 offset，
  总边数相同。
- 内存：CSR 为 `O(n·κ²)`；stencil 为 `O(n+κ²)`。
- 因此时间差异来自**常数因子**，不是渐近复杂度更高。

### 11.4 常数来源

1. **两遍 vs 一遍**：stencil Pass1 抽 Gamma 求 `S_s`，Pass2 再抽一遍 Gamma 做 gather，约 2× Gamma；
   CSR 只抽一遍。
2. **逐边 counter RNG 更贵**：stencil 每条边用 Philox4x32-10（10 轮哈希）+ Marsaglia–Tsang
   （含拒绝采样）；CSR 使用 NumPy 批量 C-level Gamma。
3. **无预计算**：stencil 每 tick 重新判断边界、计算 `Z_s`、edge id 和归一化权重；CSR 在构建期一次性
   存好邻居与权重。
4. **gather vs scatter**：stencil 按 offset gather，访存不连续；CSR 按行连续 scatter，缓存更友好。
5. **NumPy/Python 常数**：exact stencil 的向量化 Philox/MT 仍有较多数组操作和临时分配；CSR 的主要
   计算落在 NumPy 的 C Gamma 上。small 的 `n·κ²` 较小，这些固定开销占比更高；large 的 κ 更大，
   2× Gamma 与 gather 常数更明显，所以倍数从 ~11× 增到 ~16×。

### 11.5 结论与边界

- 当前差距**不代表 Rust/GPU 的相对性能**。编译实现会降低 RNG 与循环常数，GPU 还能并行化；但
  stencil 的 2× Gamma、边界/权重重算与 gather 仍然存在——它换的是内存，不是时间。
- 公平的编译版比较应使用**同语言**的 CSR 与 stencil（Rust vs Rust，或 CUDA vs CUDA），并分别报告
  per-replicate wall/migration、warmup 和 median/min/max。

## 12. GPU stencil（PyTorch f32，第三策略；现由 §17 CuPy 版替换为 gpu_stencil）

### 12.1 实现

- 新增 `scripts/direct_stencil_migration_torch.py`：与 NumPy 版相同的两遍 offset-loop、逐边
  Philox4x32-10 + Marsaglia–Tsang；GPU 上使用 **f32** 计算。
- CUDA PyTorch 不支持 `uint32/uint64` 算术，因此 Philox 的 32-bit 字用 **int64 编码**，乘法的
  高/低 32 位用 16-bit 拆分精确计算。
- 为降低 kernel launch 开销，把若干 offset 拼成一个 batch 做 Gamma 抽样（目标约 `1.5e6` 条边/batch），
  再按 offset 切片累加；这是有界的临时内存，不是完整 CSR。
- 生命周期仍在 CPU；每个 tick 做 H2D → GPU 两遍迁移 → D2H。Demo 计时把 migration 拆成
  `transfer_in / compute / transfer_out`，并计入总 migration。
- GPU 策略在 demo 中**顺序执行**（不放进 CUDA 不安全的 fork 进程池）；CPU 策略仍可多 worker。
- demo 用 `/opt/conda/bin/python` 运行；`model_core.homing_tensor` 在无 natal 时读取
  `results/homing_tensor_3type_dc0.8.npy` 缓存，因此 CPU 生命周期不需要 natal。

### 12.2 计时（exact，rate=0.5，100 ticks，per replicate mean）

| 配置 | R | CPU CSR wall / migration | NumPy stencil wall / migration | GPU stencil wall / migration | GPU in / compute / out |
|---|---|---|---|---|---|
| small 15²/k7 | 50 | 2.574 / 2.521 s | 27.356 / 27.291 s | 5.956 / 5.888 s | 0.005 / 5.861 / 0.022 s |
| large 31²/k11 | 3 | 20.752 / 20.600 s | 312.094 / 311.924 s | 22.503 / 22.312 s | 0.013 / 22.257 / 0.043 s |

- small：GPU stencil 比 NumPy stencil 快约 4.6×，但仍比 CPU CSR 慢约 2.3×；小网格下 GPU 利用率/launch
  开销占比高。
- large：GPU stencil 比 NumPy stencil 快约 14×，与 CPU CSR 接近（慢约 8%）；传输占比很小。
- 这些是 PyTorch f32 原型计时，不是 natal Rust/CUDA 的产品性能结论。

### 12.3 语义/数值自测

- Philox：GPU int64 实现 vs CPU uint32 实现，随机 counter/key 上**逐位相同**。
- Gamma：GPU f64 vs NumPy f64，最大绝对差约 `8.9e-15`；GPU f32 vs NumPy f64 约 `3.7e-6`。
- 单平面 stencil：GPU f64 vs NumPy exact 最大绝对差约 `7.1e-15`；f32 约 `5.7e-6`；同 seed
  GPU f32 两次运行逐位一致。
- 全模型：三策略最终覆盖一致（small 225/225、large 961/961）；总量均值差异约 0.1%–0.2%
  （small CPU 47211.9 / NumPy stencil 47270.1 / GPU 47228.4；large 202263.7 / 201877.4 / 202153.8）。

### 12.4 C2ST（small R=50）

- CPU vs NumPy stencil：AUC=0.614，置换 p=0.0476（20 次置换的下限，仅能说明“可检测到差异”）。
- CPU vs GPU stencil：AUC=0.575，p=0.381；NumPy vs GPU stencil：AUC=0.497，p=0.333。
- self-split：CPU AUC=0.526、NumPy stencil AUC=0.307、GPU AUC=0.608；小样本 self-split 仍有较大噪声。
- 结论边界：GPU 与两种 CPU 策略在当前 R 下未见显著可分；不能据此宣称等价。large R=3 跳过 C2ST。

### 12.5 残余

- 仅实现 f32；GPU f32 与 CPU f64 只比分布，不要求逐位。
- offset batching 使用有界临时内存；若 κ 很大需调小 batch，尚未做显存阶梯。
- GPU 顺序执行；未做多 GPU/多进程 CUDA 并行。
- 未做独立 GPU operator 脚本（本轮用一次性 Philox/Gamma/单平面检查和 demo C2ST 验证）。
- demo 在 conda 下复用 `results/homing_tensor_3type_dc0.8.npy`；该缓存需保留，或用 `.venv` 重新生成。
- 未接入 natal 产品；未做 chasing S1/S2。

## 13. 全 CSR 与 stencil 一致性检验矩阵（具体手段）

> 目标：把“结果一致”拆成可独立核对的层级，避免只用整模型 C2ST 一个指标下结论。
> 需要区分三类结论：
>
> 1. **同实现、同设备、同 seed**：要求逐位一致；
> 2. **CPU CSR vs stencil**：RNG 流、求和顺序不同，只要求分布一致；
> 3. **CPU vs GPU**：f32/f64 与设备差异，只要求容差/分布一致，不要求逐位。
>
> 下表的容差是“建议报告口径”，不是预设的硬通过阈值；最终报告必须附 R、seed、MC 误差和实际效应量。

### 13.1 分层检验矩阵

| 层级 | 对象 | 具体检验 | 主要指标 / 建议口径 | 现状 |
|---|---|---|---|---|
| L0 RNG | Philox / edge id / role | 已知测试向量；CPU vs GPU 逐位；同 key 重放；role 分离；edge id 唯一性 | 32-bit 输出逐位；同 `(seed,role,edge,counter)` 两次完全相同 | Philox CPU/GPU 已逐位；其余待补 |
| L1 采样器 | Gamma / 连续二项 / 多项 | shape<1 boost、shape≥1、极端 shape、同 key 重放、矩/KS | 同 key 逐位；大样本 mean/var 与解析值一致；f64 GPU vs CPU ~1e-14 | 已有一次性检查 |
| L2 模板/边界 | offset、目的地、权重、`Z_s` | 与 CSR 逐行比较；角/边/内部；空行；`include_center` | offset 集合完全相同；权重相对差 ≤1e-15（f64）；行和=1 | 小网格待系统化 |
| L3 分配逻辑 | `O_s`、`G_{s,d}`、`S_s`、`X_{s,d}` | **注入固定随机数**，隔离 RNG 后比较 CSR 与 stencil | 逐源 `X`、`Y` 在机器精度内；守恒误差 ≤1e-12 | 待补（强推荐） |
| L4 算子分布 | 单 tick 输出场 | per-deme 均值/方差/lag 协方差/总量/负值 | 均值在 3SE 内；方差比中位 0.9–1.1（R≥100）；lag 在 ~2SE | 已做 small/large |
| L5 整模型 | 覆盖/前沿/T50/总量/选定 deme | 同初始/释放/生命周期；配对 lifecycle RNG | 曲线 CI 重叠；无系统偏差；C2ST 用足够 R | 已做 small R=50/large R=3 |
| L6 精度/设备 | CPU f64 vs GPU f32/f64 | f64 语义桥；f32 容差；重复运行 | f64 ~1e-12；f32 单值 ~1e-5；同 seed GPU 逐位 | 部分已做 |
| L7 内存/性能 | 算子与整模型 | 峰值内存、每 tick 时间、H2D/compute/D2H | 无完整 CSR；内存 `O(n+κ²)`；时间分项 | 部分已做 |
| L8 外部 golden | NumPy CSR 镜像 vs natal Rust CPU CSR | 同场/同 seed 的分布对照 | 均值/方差/协方差/总量一致；先验证镜像 | **待补** |
| L9 阴性对照 | stencil/cpu 自身、self-split | 同方法分组应不可分；不应有系统偏差 | C2ST AUC 在 0.5 附近；无单向偏差 | 部分已做 |

### 13.2 RNG 与 edge id 的具体检查

1. **Philox 已知答案**：用 Random123/公开 Philox4x32-10 测试向量核对 `(counter,key)→4×32-bit`；
   CPU uint32 与 GPU int64 编码实现必须逐位相同。
2. **计数域分离**：同一 tick/plane 内，`outbound_A`、`outbound_B`、`gamma` 必须使用不同 role；
   同一 role 下不同 `(tick, plane, s, d)` 的 edge id 不得碰撞。对测试范围内的 edge id 做唯一性检查。
3. **counter 位宽**：至少覆盖 64-bit edge id + 64-bit draw counter；测试接近 2^32 的 id/counter
   不发生截断或别名。
4. **两遍重放**：Pass1 与 Pass2 对同一 `(seed,role,edge)` 必须得到完全相同的 `G`；在
   `direct_stencil_migration.py` 中可直接断言 `gamma_draw` 两次输出 `np.array_equal`。
5. **批量/并行不变性**：CPU 下改 `jobs`、GPU 下改 offset batch size，单个 replicate 的输出应保持不变
   （RNG 按 edge 独立、求和顺序固定）。这是发现共享 RNG/隐式全局状态的直接测试。
6. **Gamma 边缘分支**：覆盖 `shape <= EPS`、`shape < 1`（boost）、`shape >= 1`、极大 shape 的
   正态近似；用大样本 KS/矩检验，并报告样本量与容差。

### 13.3 模板、边界与权重

- 对 **small** 网格做**全量逐源**比较：offset 集合、目的地顺序（或集合）、原始权重、归一化权重、
  `Z_s`、CSR 行和。
- 对 **large** 网格做抽样行（内部/四边/四角/中心附近）+ 解析推导；抽样后不得宣称“全量一致”。
- 分支覆盖：`N_s=0`、`N_s<=1`、`O_s<=1`、`S_s<=EPS`、空行、`1×1` 网格、角/边/内部、
  `rate=0`/`rate=1`、非均匀计数场、矩形网格、`wrap`/drop、`include_center`。
- 模板压缩版 vs 完整 kernel 版：同 seed 下输出**逐位一致**；若顺序不同，记录差异来源。
- 检查所有输出 finite、非负、逐源守恒、全局守恒；任何 NaN/Inf 直接失败。

### 13.4 注入随机数的分配逻辑检验（强推荐）

随机流不同会掩盖分配逻辑的错误。做法：

1. 在小网格上人为生成固定的 `O_s`、`G_{s,d}`（或固定的 `X_{s,d}` 比例），不调用随机数；
2. 用这些值分别跑 CPU CSR 的 scatter 与 stencil 的 Pass1/Pass2（可给 stencil 增加“注入模式”）；
3. 比较 `S_s`、逐源 `X_{s,d}`、`Y_d`。

这样可以精确检查：

- 权重归一化、边界丢界、中心排除、`O_s<=1`/`S_s<=EPS` 的确定性回退；
- 逐源守恒、全局守恒、求和顺序差异的量级；
- 不依赖 RNG 是否实现相同，是发现“算法逻辑错”的最强单元测试。

建议容差：f64 下逐元素相对误差 ≤1e-12（或报告实际最大绝对/相对差）；守恒误差 ≤1e-12。

### 13.5 算子级随机分布对照

CPU CSR 为 golden；stencil 为候选。至少报告：

1. **per-deme 均值**：`mean_stencil[d] - mean_cpu[d]`，SE=`sqrt(var_cpu/R + var_stencil/R)`；
   报告中位/最大相对差，以及 `|diff|>3SE` 的 deme 比例。
2. **per-deme 方差比**：`Var_stencil/Var_cpu` 的中位、p05、p95；附 bootstrap CI。
   R 较小时同时报告方差比自身的 MC 误差（约 `sqrt(2/(R-1))`），避免把噪声当偏差。
3. **lag 平均协方差**：`(0,0),(0,1),(1,0),(1,1),(0,2),(2,0)` 等；用 bootstrap SE 报告 diff。
   不要用全协方差矩阵 Frobenius 误差作为唯一指标（低 R 时噪声主导）。
4. **总量**：每次 replicate 总和 mean/std；CPU/stencil 的 std 应在浮点噪声量级。
5. **负值比例**：应为 0；若不为 0，报告位置、量级和是否来自浮点误差。
6. **边际分布**：per-deme KS/AD 检验（注意多重比较，用 BH/Bonferroni 校正并报告效应量），
   以及 pooled energy distance / MMD；KS 显著不等于模型不可用，需看效应量。
7. **C2ST/等价检验**：R 足够大（建议至少 100；50 只作观察）时，报告 AUC/accuracy、
   self-split 校准、置换 p；若要声称“可合并”，预先设定 `delta` 并做 TOST 等价检验，
   不能仅凭“p>0.05”宣称等价。
8. **阴性对照**：stencil vs stencil 的自分组、CPU CSR vs CPU CSR 的自分组；若阴性对照明显偏离 0.5，
   先检查 C2ST 流程/样本量，而不是解释方法差异。

### 13.6 整模型对照

- 固定同一初始态、释放、生命周期、tick 数；lifecycle RNG 用同一 seed（配对降方差），
  migration RNG 各策略独立。
- 指标：覆盖曲线（多个阈值）、前沿半径、T50/T90、总量、选定 deme 的 drive/non-egg/juvenile
  mean±SD、结局分类/共存时长。
- 用 bootstrap CI 比较曲线差异；不只报最终值。
- C2ST 需 R 足够；小 R 的 self-split 偏差只作噪声处理。必要时用 TOST 给出等价边界。
- 每个 tick 做不变量监测：非负、有限、总量守恒、逐源守恒（若可插桩）；记录最大漂移。

### 13.7 精度与设备一致性

- CPU CPU-CSR/NumPy stencil：f64；同 seed 同实现逐位。
- GPU f64 vs CPU exact：作为语义桥，期望 ~1e-12 或更好；若明显更大，先查 RNG/归约顺序。
- GPU f32 vs CPU f64：只比分布；同时报告单值最大绝对/相对差（当前约 1e-5 量级）和
  100 tick 误差增长是否受控。
- GPU f32 同 seed 两次运行应逐位；改变 batch size/重复运行应保持不变（若改变，说明有原子加/
  非确定归约或隐式共享状态）。
- CPU vs GPU 不要求逐位；不要用 GPU f32 的逐位结果去证明 CPU CSR 语义。

### 13.8 外部 golden 与交叉引擎

- 先用小网格验证 **NumPy CSR 镜像 vs natal Rust CPU CSR** 的分布一致，再把它当 golden；
  否则当前所有“CPU CSR”结论都只是镜像结论。
- 若 natal 侧可插桩，比较 `O_s`、`S_s` 的分布；若不可，至少比较单 tick `Y` 的均值/方差/lag。
- 用**注入随机数**可绕过 RNG 差异，直接比较 natal CSR 的 scatter 与 stencil 的分配逻辑（如果
  natal 侧允许注入）。

### 13.9 内存与性能验证（辅助但不是正确性）

- 峰值内存 vs 公式：`O(n+κ²)`；确认没有完整 CSR / forward scratch / reverse CSR。
- GPU offset batching 是**有界临时内存**（约 `batch·P·n` 条边），报告 batch 上限与显存占用；
  不要把 batching 误称为完整 CSR。
- 每 tick 时间拆成 H2D / compute / D2H；CPU 策略报告 per-replicate wall/migration；
  固定 warmup、重复次数、min/median/max。
- 时间阶梯：`15²/k7、31²/k11、60²/k11、120²/k21、300²/k21`，用同场/同核/同 rate，
  量化 GPU 与 CPU CSR 的交叉点；当前只测了两个点。

### 13.10 统计严谨性与报告口径

- 预先声明 R、seed、指标、容差和等价边界；不得看到结果后再改阈值。
- 同时报告**效应量**（均值差、方差比、AUC、C2ST accuracy）和**不确定性**（SE/CI/p），
  不只报 p 值。
- 多重比较：per-deme KS/AD/均值检验用 BH/Bonferroni；报告校正前后结果。
- 置换 p 有下限（如 20 次置换最小 0.0476）；要更细的 p 需增加置换次数。
- 低 R 的 self-split C2ST 不能作为正确性证据；小 R 的“AUC<0.5”优先当作噪声。
- 区分“未检测到差异”和“等价”：后者需要 TOST/预定义 delta 和足够 R。

### 13.11 当前已实现与待补

**已实现**

- `direct_stencil_operator.py`：均值/方差比/lag 协方差/总量/负值/逐源守恒/同 seed 逐位/Gamma 重放。
- `compare_stencil_demo.py`：三策略整模型、覆盖/前沿/总量/选定 deme、C2ST（R≥30）。
- GPU：Philox CPU/GPU 逐位、Gamma f64/f32 误差、单平面 f64/f32 对拍、同 seed 重复。

**优先待补**

1. 注入随机数的 CSR vs stencil 分配逻辑对拍（§13.4）。
2. 模板/offset/权重/`Z_s` 的 small 全量 + large 抽样审计（§13.3）。
3. per-deme KS/AD + pooled energy/MMD，以及多重比较校正（§13.5）。
4. NumPy CSR 镜像 vs natal Rust CPU CSR 的分布交叉核对（§13.8）。
5. CPU jobs / GPU batch size 的输出不变性测试（§13.2）。
6. f32 误差随 tick 增长、峰值显存、n×κ 时间阶梯（§13.7/§13.9）。
7. C2ST 的 TOST 等价检验与更大置换次数（§13.10）。

## 14. Rust GPU stencil 重写计划（ctypes cdylib，第四策略）

> 状态：**计划已定，待实施**。目标是先把当前 PyTorch `gpu_stencil` 的 Python 算法用 Rust 重写，作为
> `rust_stencil` 第四策略接入现有 small/large demo；不引用 natal 代码，也不修改 natal。

### 14.1 范围与用户已确认的决策

- 新策略名：`rust_stencil`，与现有 `cpu`、`stencil`、`gpu_stencil` 并列；**不替代** torch 版。
- 现有 `compare_stencil_demo_small.html` 和 `compare_stencil_demo_large.html` 直接覆盖重跑，变为四策略：
  - 4 张热图、4 条 selected-deme 曲线；
  - small R=50 做 4×4 C2ST；large R=3 仍跳过 C2ST；
  - timing 表 4 行，`rust_stencil` 同样拆分 H2D / compute / D2H。
- 运行环境：在 `/opt/conda/bin/python` 下同时加载 torch（`gpu_stencil`）和 Rust `.so`（`rust_stencil`）；
  不依赖 natal，继续用 `results/homing_tensor_3type_dc0.8.npy` 缓存。
- Rust 版限定：
  - **f32**；
  - **continuous sampling**；
  - **非周期边界（wrap=False）**：越界邻居丢弃，剩余权重按 `Z_s` 归一化；
  - **标量 rate**：与当前 Python demo 一致，一个 `f32` 应用于所有平面/deme/成虫年龄；juvenile 不迁移。
    暂不做 per-plane、per-deme、per-sex/age 或时空变化的 rate 数组；每个 tick 传入不同标量是允许的。
- 新 chasing 测试只使用 `rust_stencil`（或把 `rust_stencil` 视为改进后的 GPU 路径）；CPU CSR/NumPy stencil
  只用于迁移 backend 一致性验证。

### 14.2 Rust crate 结构

```text
hexagon_spatial_test/chasing_model/scripts/rust_gpu_stencil/
├── Cargo.toml          # cudarc 0.19.9 (cuda-13020)；不依赖 pyo3/numpy/natal
├── src/
│   ├── lib.rs          # C ABI：create/upload/run/download/destroy
│   ├── rng.rs          # SplitMix64、Philox4x32-10 host reference、edge id
│   ├── plan.rs         # kernel 校验、offset、Z_s、边界
│   └── kernels.rs      # NVRTC 编译/launcher；源码见共享 .cu
└── Cargo.lock
```

共享 CUDA 源码：`hexagon_spatial_test/chasing_model/scripts/gpu_stencil_kernels.cu`，
由 Rust `include_str!` 与 CuPy `RawModule` 共用。

构建产物：`.venv/gpu_stencil_target/release/libgpu_stencil_rs.so`（建议放在被 ignore 的 `.venv` 下）。

Python 包装：

```text
scripts/gpu_stencil_rs.py   # ctypes 加载 .so，提供 GpuStencilMigrator
```

- 库名固定为 `libgpu_stencil_rs.so`。
- 构建时把 `CARGO_TARGET_DIR` 指向 `.venv/gpu_stencil_target`（已被 `.venv` 忽略），避免把构建产物
  留在跟踪树；Python 包装优先读 `GPU_STENCIL_RS_LIB`，否则依次查找 crate 的 `target/` 和
  `.venv/gpu_stencil_target/`。
- 使用 ctypes 的原因：同一 `.so` 可被 conda Python 3.11 与 `.venv` Python 3.13 加载，不需要为两个
  Python ABI 分别构建 PyO3 扩展。

### 14.3 C ABI 与 Python API

C ABI（返回状态码；Python 侧转成异常）：

```text
gpu_stencil_create(rows, cols, n_planes, kernel_ptr, kernel_len, out_handle)
gpu_stencil_upload(handle, fields_ptr)
gpu_stencil_run(handle, rate, seed, tick)
gpu_stencil_download(handle, out_ptr)
gpu_stencil_destroy(handle)
```

Python：

```python
from gpu_stencil_rs import GpuStencilMigrator

mig = GpuStencilMigrator(rows, cols, n_planes, kernel)
mig.upload(fields)             # f32 (P, rows*cols), H2D
mig.run(rate, seed, tick)      # 2 个 CUDA kernel，同步结束
out = mig.download()           # f32 (P, rows*cols), D2H
# 或 out = mig.migrate(fields, rate, seed, tick)
```

- 输入/输出必须是 C-contiguous `float32`；Python 包装负责校验和复制。
- `kernel` 是当前 Python demo 的归一化 kernel；Rust 内部跳过中心、计算 `Z_s`、处理非 wrap 边界。
- `upload/run/download` 分开是为了保留 H2D / compute / D2H 计时。

### 14.4 Rust 算法（与当前 torch gpu_stencil 对齐）

- **RNG**：独立实现 SplitMix64、Philox4x32-10、128-bit counter：
  - `c0,c1 = edge_id` 低/高 32 位；
  - `c2,c3 = draw block` 低/高 32 位；
  - 每条边独立 `RngState`，`outbound_A`/`outbound_B`/`gamma` 使用不同 role key；
  - edge id：
    ```text
    base = (tick*n_planes + plane) * n*n
    outbound: base + source
    gamma:    base + source*n + destination
    ```
  - 24-bit uniform `(u32 >> 8) * 2^-24`；Box-Muller normal，`u1 >= 1e-7`。
- **Gamma**：Marsaglia–Tsang；`shape<1` boost；`shape<=EPS -> 0`；大 shape 用正态近似。
- **连续二项**：`rate<=EPS -> 0`、`rate>=1-EPS -> value`、`value<=1+EPS -> value*rate`；
  否则 Beta 比例 = `Ga/(Ga+Gb)`，`alpha=max(rate*(value-1),EPS)`，`beta=max((1-rate)*(value-1),EPS)`。
- **两个 kernel**：
  - `stencil_prepare`：每线程一个 `(plane, source)`；抽 `O_s`；遍历 offset，用 per-edge RNG 抽 `G`，
    累加 `S_s`；写 `Y=N-O`、`O`、`S`。
  - `stencil_gather`：每线程一个 `(plane, destination)`；遍历 offset，用同一 edge key 重放 `G`；
    `X=O_s*G/S_s`（`O_s<=1` 或 `S_s<=EPS` 时用 `O_s*w`）；固定顺序求和写 `Y_d`。
- 无 atomics；每线程本地求和；f32。
- `rate` 是标量参数，所有平面共用；`rate=0/1` 走短路。

### 14.5 Python demo 集成

- `compare_stencil_demo.py`：
  - `STRATEGIES = ("cpu", "stencil", "gpu_stencil", "rust_stencil")`；
  - `DISPLAY` 同步为 4；`COLORS` 增加 `rust_stencil`；
  - 新增 `stencil_migrate_data_rust`，内部用 `GpuStencilMigrator` 的 upload/run/download 计时；
  - GPU 策略顺序执行；CPU 策略仍可多 worker；
  - C2ST 使用 `list(DISPLAY)`，small R=50 生成 4×4，large R=3 跳过。
- 现有 torch `gpu_stencil` 保留为 reference；Rust 验证通过后再决定是否删除或降级。
- 新的 chasing demo 只使用 `rust_stencil`（或 `gpu_stencil` 的 Rust 后端），不再跑 CPU CSR/NumPy stencil 大场。

### 14.6 验证计划

1. Rust host 测试：SplitMix64/Philox 已知向量、edge id、offset/Z、形状/非法输入。
2. GPU 单平面：
   - 同 seed 两次 `rust_stencil` 逐位；
   - `rust_stencil` vs torch `gpu_stencil`：同 seed 输出差异、分布；
   - `rust_stencil` vs NumPy exact/CPU CSR：均值、方差比、lag 协方差、总量、负值、守恒。
3. 边界：角/边/内部、`O_s<=1`、`S_s<=EPS`、空行、`rate=0/1`、`n_planes=1`。
4. 全模型四策略：small R=50、large R=3；覆盖/前沿/总量/选定 deme/4×4 C2ST；timing。
5. 构建/静态检查：Rust `cargo fmt --check`、`cargo clippy -- -D warnings`、`cargo test`；
   Python `ruff`、`py_compile`。
6. 不改 natal，因此不触发 natal 产品门禁；`phase0` 理论上不受影响，可作为额外 sanity check。

### 14.7 构建与运行

```bash
cd /home/jovyan/node2/natal-core
source .venv/bin/activate
export RUSTUP_HOME="$PWD/.venv/rustup" CARGO_HOME="$PWD/.venv/cargo"
export PATH="$PWD/.venv/cargo/bin:$PATH"
export LD_LIBRARY_PATH="/opt/conda/lib:/opt/conda/lib/python3.11/site-packages/nvidia/cu13/lib:$LD_LIBRARY_PATH"

cd hexagon_spatial_test/chasing_model/scripts/rust_gpu_stencil
CARGO_TARGET_DIR="/home/jovyan/node2/natal-core/.venv/gpu_stencil_target" cargo build --release
# 产物：.venv/gpu_stencil_target/release/libgpu_stencil_rs.so
```

运行四策略 demo（conda 提供 torch；Rust 通过 ctypes 加载同一 `.so`）：

```bash
cd /home/jovyan/node2/natal-core
export GPU_STENCIL_RS_LIB="$PWD/.venv/gpu_stencil_target/release/libgpu_stencil_rs.so"
/opt/conda/bin/python hexagon_spatial_test/chasing_model/scripts/compare_stencil_demo.py \
    --configs small --reps 50 --jobs 8
/opt/conda/bin/python hexagon_spatial_test/chasing_model/scripts/compare_stencil_demo.py \
    --configs large --reps 3 --jobs 3
```

### 14.8 里程碑

- [x] R1：crate 骨架、host RNG/plan 单元测试（6 passed）。
- [x] R2：CUDA `stencil_prepare`/`stencil_gather`、C ABI、Python ctypes 包装。
- [x] R3：单平面 Rust vs torch/NumPy 语义与分布对照（见 §14.10）。
- [x] R4：small/large 四策略 HTML 重跑（small R=50、large R=3）。
- [ ] R5：chasing 测试切换到 Rust GPU 路径；torch 版去留再定。

### 14.9 风险

- C ABI 指针/生命周期错误；Python 包装必须校验形状、dtype、连续性、空指针。
- f32 数学函数与 torch 可能有末位差异；只要求分布一致，逐位作为观察项。
- 每线程循环 offset 的性能未知；需要与 torch/CPU 实测比较。
- 暂不支持 wrap、discrete、per-plane/per-deme/per-age rate；遇到这些输入应显式报错。
- GPU 共享，长跑前后看 `nvidia-smi`；Rust `.so` 需与 CUDA 13.0/cudarc 0.19.9 匹配。
- 不改 natal，避免产品门禁；但新 crate 仍需独立测试，不能把未验证的 `.so` 当作可信结果。

### 14.10 实施结果（2026-11；四策略历史，当前三策略见 §17）

**构建/运行**：Rust cdylib 已按 §14.7 构建；`libgpu_stencil_rs.so` 位于
`.venv/gpu_stencil_target/release/`。small/large 均在 conda Python 下、与 torch `gpu_stencil` 同进程运行。

**small R=50（15²/k7/avd0.8，100 ticks）**

| 策略 | wall / migration (s/rep) | in / compute / out (s/rep) | 最终覆盖 | 总量 mean |
|---|---|---|---|---|
| cpu | 2.752 / 2.687 | 0 / 2.687 / 0 | 225/225 | 47211.9 |
| NumPy stencil | 42.379 / 42.266 | 0 / 42.266 / 0 | 225/225 | 47270.1 |
| torch gpu_stencil | 11.336 / 11.136 | 0.028 / 10.903 / 0.205 | 225/225 | 47228.4 |
| **Rust rust_stencil** | **0.091 / 0.027** | **0.003 / 0.020 / 0.004** | 225/225 | 47237.0 |

**large R=3（31²/k11/avd1.5，100 ticks）**

| 策略 | wall / migration (s/rep) | in / compute / out (s/rep) | 最终覆盖 | 总量 mean |
|---|---|---|---|---|
| cpu | 27.332 / 26.994 | 0 / 26.994 / 0 | 961/961 | 202263.7 |
| NumPy stencil | 778.292 / 777.918 | 0 / 777.918 / 0 | 961/961 | 201877.4 |
| torch gpu_stencil | 44.877 / 44.166 | 0.678 / 42.452 / 1.037 | 961/961 | 202153.8 |
| **Rust rust_stencil** | **0.415 / 0.089** | **0.017 / 0.053 / 0.019** | 961/961 | 201847.9 |

**算子级验证（`validate_rust_stencil.py`）**

- small R=100：Rust vs torch 平均相对差最大约 `1.7e-8`；方差比中位≈1；Rust 同 seed 逐位一致。
- large R=50：Rust vs torch 平均相对差最大约 `5.9e-8`；方差比中位≈1；Rust 同 seed 逐位一致。
- Rust vs NumPy exact 的均值/方差/lag 协方差在 MC 误差内；总量守恒；负值 0。
- 计时（单平面，validation 脚本）：small cpu/torch/Rust = `0.087 / 0.093 / 0.00043 s/rep`；
  large = `0.324 / 0.113 / 0.00079 s/rep`。Rust 的 native per-thread 实现比 torch batching 快很多，
  但仍以算子级矩/协方差验证其正确性，而不是只看速度。

**C2ST 注意**

- small R=50 的 4×4 C2ST 中，`gpu_stencil` vs `rust_stencil` 的 AUC 出现 `0.129`；但同一次算子级
  R=100/50 对拍显示两者均值/方差/lag 几乎完全一致。这是小 R、高维特征下 C2ST/逻辑回归的不稳定
  （self-split 也出现 0.307/0.608 等异常），**不应解读为 Rust 与 torch 分布不同**。
- C2ST 仅作为观察项；结论以算子级矩/协方差和重复性为准。

## 15. Rust 相对 Python/torch 的性能差异（原因分析）

### 15.1 实测

| 配置 | torch `gpu_stencil` migration | Rust `rust_stencil` migration | 倍数 |
|---|---|---|---|
| small 15²/k7，100 ticks，R=50 | 11.136 s/rep | 0.027 s/rep | ~410× |
| large 31²/k11，100 ticks，R=3 | 44.166 s/rep | 0.089 s/rep | ~495× |

wall time（含 lifecycle）从 `11.3 → 0.091 s/rep`（small）、`44.9 → 0.415 s/rep`（large），约 100×；
migration 本身的倍数更大（400–500×），compute 分项的倍数约 500–800×。这不是 GPU 硬件或模型变化，
而是实现层次的差异。

### 15.2 原因

1. **torch 版是 Python 层原型**
   - 每个 tick 把 offset 分批，每批构造 `source_cat/destination_cat/weight_cat/alpha/edge` 等大量张量；
   - `_gamma_draw` 的拒绝采样循环多次 `bool(any())`，每次都会触发 host↔device 同步；
   - 每个 offset/batch 产生多个 kernel launch；
   - 有 advanced indexing、临时 buffer、Python 循环和函数调用开销。
   在 `P=48, n=225/961, k=7/11` 的规模下，这些开销远大于实际 GPU 数学计算。

2. **Rust 版是定制 CUDA kernel**
   - 每个 tick 只有 **2 个 kernel**：`stencil_prepare` + `stencil_gather`；
   - 每个线程负责一个 `(plane, source)` 或 `(plane, destination)`，在 kernel 内循环所有 offset；
   - RNG 状态在寄存器/局部变量中，Gamma 采样内联；无逐边 scratch、无 atomics；
   - 没有 Python 循环、没有逐 offset launch、没有 host-device 同步（只在 tick 末尾 synchronize）。

3. **wall 与 migration 的差别**
   - wall 还包含 CPU lifecycle（繁殖/存活/老化）和记录；Rust migration 变得很小后，lifecycle 成为
     固定底噪，所以 wall 的倍数（~100×）小于 migration/compute 的倍数（~400–800×）。

4. **不是“Rust 比 NumPy CPU 快 100×”的普适结论**
   - 这是“定制 CUDA kernel”对“Python 层 torch 原型”的比较；如果 torch 也写成单 kernel/CUDA graph/
     自定义 op，差距会大幅缩小。
   - Rust 的快速来自消除 host 编排和 launch 开销，不代表未来 natal 产品路径的最终性能。

### 15.3 正确性证据（为什么不是“跳过了计算”）

- 算子级 small R=100 / large R=50：Rust vs torch 平均相对差最大 ~`1.7e-8 / 5.9e-8`，方差比中位≈1，
  lag 协方差几乎一致。
- Rust vs NumPy exact：均值/方差/lag 在 MC 误差内；总量守恒；负值 0。
- 同 seed 两次 Rust 运行逐位一致；单 tick 输出与 torch 接近（f32 差异 ~`1e-5` 量级）。
- Rust compute 约 `0.2 ms/tick`（small）、`0.5 ms/tick`（large），对相应 edge 数是合理的。

### 15.4 边界

- Rust 版目前 f32、continuous、非 wrap、标量 rate；性能数字只对应这些配置。
- `torch` 版保留为 reference；它的慢不代表 GPU 不可用，而是原型实现开销大。
- 性能比较不是本项目的生物结论；chasing 结论仍以覆盖/前沿/共存/固定概率为准。

## 16. C2ST 改进方案（已实施，见 §18）

### 16.1 当前 C2ST 的问题

已归档的 `_archive/chasing_model/scripts/compare_strategies_v3.py` 的 C2ST 在 small R=50 下出现：

- `gpu_stencil` vs `rust_stencil`：accuracy≈0.18、AUC≈0.13、置换 p=1.0；
- `stencil` 自比（25 vs 25）：accuracy≈0.32、AUC≈0.31、p=1.0；
- 但算子级 R=100/50 的 Rust vs torch 均值/方差/lag 几乎完全一致。

原因不是模型分布不同，而是 C2ST 方法/特征在当前设置下不稳定：

1. **样本量小**：R=50；自比只有 25 vs 25；5 折 CV 的验证折很小。
2. **特征维数高**：`_feature_matrix` 约 45 维（4 tick × 9 量 + mean/SD/T50），相对样本量偏大。
3. **近常数/饱和特征**：coverage、front、T50 等在晚期常接近常数；微小差异被标准化放大。
4. **分类器过拟合**：逻辑回归 `L2=1e-2` 偏弱；高维小样本下容易过拟合/反相关。
5. **p 值口径**：`_c2st_pair` 的 p 只基于 accuracy 的单侧 `null >= observed`；accuracy 低于 0.5
   时 p=1，不代表“分布相同”，也不代表“分布不同”。AUC 没有进入 p 值。
6. **配对 seed**：`gpu_stencil` 与 `rust_stencil` 共享 lifecycle/edge key，轨迹是配对的；C2ST 却把
   它们当独立样本。配对方法更适合做逐 replicate 的配对差异检验。

### 16.2 改进方案（分阶段）

**阶段 1：修数据/特征**

- C2ST 至少用 small R=100–300；R=50 只作探索。
- 去掉零方差/近零方差特征；对特征做稳健标准化（用 pooled 或训练折；SD 下限）。
- 降维：PCA/FPCA 到 10–20 维，或手工选少量稳定特征：
  - 4 个 tick 的 4 个 selected deme drive（16 维）；
  - 4 个 tick 的总量（4 维）；
  - 4 个 tick 的 front（4 维）；
  - T50（1 维）；
  - 合计约 25 维，仍建议 PCA。
- 对 `gpu_stencil` vs `rust_stencil`，优先做**配对分析**：同 seed/tick 的逐特征差、均值差 CI、
  Wilcoxon/配对 t；C2ST 不是最适合的工具。

**阶段 2：改检验**

- 用**双侧/绝对偏差**：检验 `|accuracy-0.5|` 或 `|AUC-0.5|`，而不是单侧 accuracy。
- 增加置换次数（B=200–999），报告置换 p 的下限；不要用 20 次置换的 0.0476 当精细 p。
- 用更强的正则（L2=0.1–1.0）或更简单的分类器（最近质心、线性判别）以减少过拟合。
- 校准：对每个方法做多次 self-split（如 20 次），报告 self-split AUC 的分布，而不是单次值。
- 等价检验：预先设 `delta`（如 AUC 0.5±0.1），用 TOST 或 bootstrap CI 判断“可合并”；
  “p>0.05”不能证明等价。
- 辅助/替代：MMD、energy distance、per-deme KS/AD（带 BH 校正）；算子级矩/协方差仍是主证据。

**阶段 3：报告口径**

- 主结论用算子级：per-deme 均值、方差比、lag 协方差、总量、守恒、负值。
- 整模型用覆盖/前沿/T50/总量/选定 deme 的 CI；C2ST 只作辅助。
- 若 C2ST 的 self-split 明显偏离 0.5（如 0.31/0.61），先检查特征/R/分类器，不要解释为方法差异。
- 对 GPU vs Rust：报告配对差异的均值/CI，而不是 C2ST AUC。

### 16.3 建议的实现步骤

1. 新脚本 `scripts/c2st_improved.py`（不改现有 HTML）：
   - 读取 `results/stencil_demo/*/series.npz`；
   - 构造低维/去饱和特征，或 PCA；
   - 实现双侧置换、B=999、多次 self-split、TOST/MMD；
   - 输出 JSON（AUC/accuracy、CI、p、self-split 分布）。
2. 先用 small R=50 的现有 series 验证实现；这些数据不足以下结论，只检查代码与校准。
3. 再用 small R=100–300 的新结果做正式 C2ST；large 只在 R≥30 时做，否则只报曲线/矩。
4. 将 C2ST 结论与算子级矩/协方差、覆盖/前沿 CI 一起报告；不一致时以矩/协方差和配对差异为准。

### 16.4 判读建议

- **不要**用当前 `acc=0.18/AUC=0.13` 或 `self acc=0.32/AUC=0.31` 声称 Rust 与 torch 分布不同；
  它们与算子级结果矛盾，且 p=1.0。
- 若改进后的 C2ST 在 R≥100 下 AUC 仍显著偏离 0.5，先检查是否有系统性 f32 偏差；若有，再用
  配对差异定位是哪个特征/时间点。
- 最终“是否可合并”应结合生物学指标（覆盖、前沿、共存/固定概率）预设容差，而不是只看 C2ST。

## 17. CuPy RawKernel 后端（替换 Python `gpu_stencil`）

### 17.1 动机与决策

- 原 `gpu_stencil` 是 PyTorch 张量拼装原型：每 tick 按 offset/batch 构造大量张量、多次
  `bool(any())` 同步、逐 offset kernel launch，速度远慢于 Rust。
- 为让“Python 后端”与 Rust 对齐，新增 CuPy RawKernel 版：Python 只做 upload/run/download，
  实际计算是编译好的 CUDA kernel。
- 当前 HTML 只展示：
  - `cpu`：NumPy CPU CSR；
  - `gpu_stencil`：CuPy RawKernel；
  - `rust_stencil`：Rust cdylib。
  CPU NumPy `stencil` 因耗时过长不再展示；代码保留在仓库中。
- torch 版 `direct_stencil_migration_torch.py` 保留为 reference，但不再被 compare 调用。

### 17.2 实现

- 新增 `scripts/direct_stencil_migration_cupy.py`：`CuPyStencilMigrator`；
  - `cp.RawModule` 编译两个 kernel；
  - `upload/run/download/migrate`；
  - f32、continuous、非 wrap、标量 rate，与 Rust 版一致。
- CUDA 源码抽到共享文件 `scripts/gpu_stencil_kernels.cu`：
  - Rust `kernels.rs` 用 `include_str!`；
  - CuPy 直接读取同一文件；
  - 两后端使用完全相同的 RNG/Gamma/stencil 源码。
- `compare_stencil_demo.py`：
  - `STRATEGIES/DISPLAY = ("cpu","gpu_stencil","rust_stencil")`；
  - `gpu_stencil` 内部改为 CuPy；
  - C2ST 面板暂保持原样（评估体系重构见 `RandomnessRealization.md` 附录 F，尚未实施）。
- 运行环境：独立 Python 3.11 venv `~/.venvs/hex-cupy`，安装
  `numpy/scipy/matplotlib/cupy-cuda13x`；不需要 torch/natal。

### 17.3 结果（per replicate 实际时间）

**small 15²/k7/avd0.8，100 ticks，R=50**

| 策略 | wall / migration | in / compute / out | 覆盖 | 总量 mean |
|---|---|---|---|---|
| cpu | 2.631 / 2.572 s | 0 / 2.572 / 0 | 225/225 | 47211.9 |
| **gpu_stencil（CuPy）** | **0.066 / 0.0165 s** | **0.00304 / 0.01215 / 0.00131** | 225/225 | 47232.7 |
| **rust_stencil** | **0.070 / 0.0219 s** | **0.00134 / 0.01927 / 0.00125** | 225/225 | 47237.0 |

**large 31²/k11/avd1.5，100 ticks，R=3**

| 策略 | wall / migration | in / compute / out | 覆盖 | 总量 mean |
|---|---|---|---|---|
| cpu | 21.489 / 21.318 s | 0 / 21.318 / 0 | 961/961 | 202263.7 |
| **gpu_stencil（CuPy）** | **0.195 / 0.039 s** | **0.00707 / 0.02917 / 0.00268** | 961/961 | 201974.4 |
| **rust_stencil** | **0.210 / 0.055 s** | **0.00361 / 0.04883 / 0.0029** | 961/961 | 201847.9 |

### 17.4 算子级验证

`results/cupy_gpu_stencil_validation.json`：

- small R=100：CuPy vs Rust 平均相对差最大 ~`1.45e-8`；CuPy vs CPU ~`3.4e-8`；方差比≈1。
- large R=50：CuPy vs Rust ~`5.1e-8`；CuPy vs CPU ~`1.4e-4`；方差比≈1。
- 同 seed 两次 CuPy 逐位一致；总量守恒；负值 0。
- 单平面计时：small CuPy/Rust=`0.00036/0.00017 s/rep`；
  large=`0.00055/0.00051 s/rep`（CuPy 的 Python/ctypes 开销使 small 略慢，large 接近）。

### 17.5 残余

- CuPy 依赖在独立 venv，不在 natal 产品依赖中；运行 demo 需设置 CUDA `LD_LIBRARY_PATH`。
- 共享 `.cu` 源重构后 Rust/PyTorch/CuPy 语义一致，但仍以算子级矩/协方差和守恒为准。
- C2ST 当前仍是旧实现；其 R=50 不稳定问题见 `RandomnessRealization.md` 附录 F，评估重构尚未实施。
- CPU NumPy stencil 不在 HTML 展示；仍保留用于小规模验证。
- 未接入 natal，未做 chasing S1/S2；未 commit/push。

## 18. 一致评估替换实施结果（Energy Distance / MMD）

### 18.1 实现

- 新增 `scripts/consistency_metrics.py`：
  - 算子级 `operator_summary`：per-deme 均值差/3SE、方差比 + bootstrap CI、lag 协方差、
    总量/守恒/负值；
  - 整模型：特征清洗、pooled 稳健标准化、Energy Distance（无偏 U-statistic）、
    RBF-MMD²（无偏 U-statistic）、B=999 置换检验、K=20 self-split 阴性对照；
  - R<30 时整模型多维检验自动跳过。
- 新增 `scripts/operator_consistency.py`：
  - 对 small/large 的 CPU CSR、CuPy `gpu_stencil`、Rust `rust_stencil` 做单 tick 算子级采样；
  - 输出 `results/operator_consistency.json`。
- 新增合成数据测试 `tests/test_consistency_metrics.py`（7 passed）。
- 修改 `compare_stencil_demo.py`：
  - 移除 C2ST/AUC/accuracy 调用与图片；
  - 新增算子级一致性汇总表；
  - 新增 Energy Distance / MMD² 下三角热图，并在 HTML 中**并排一行展示**（下三角为观测值 +
    置换 p，对角线为 self-split 均值；颜色越深/数值越大表示分布越远）；
  - HTML 文案改为中文，并为两个指标写明“怎么看/说明了什么”；
  - timing 表新增 `total elapsed (s)`：每个策略整个 batch 的实际流逝时间（不是多 worker 时间之和）。
- 旧 C2ST 函数随 `compare_strategies_v3.py` 归档到 `_archive/chasing_model/scripts/`；当前 demo 不再调用。

### 18.2 HTML 结果

- small R=50：特征 25 → 保留 17；Energy/MMD 置换 p：
  - CPU vs CuPy：`0.647 / 0.634`；
  - CPU vs Rust：`0.358 / 0.327`；
  - CuPy vs Rust：`0.943 / 0.929`。
  → 均未检测到显著分布差异；p>0.05 不等于分布完全相同。
- large R=3：R<30，跳过整模型 Energy/MMD，HTML 明确标注。
- timing 的 `total elapsed`（small / large）：
  - cpu `19.338 / 23.316 s`；
  - CuPy `3.482 / 0.630 s`；
  - Rust `3.703 / 0.651 s`。
- 无偏 U 统计量在同分布下期望为 0，有限样本可出现接近 0 的微小负值；热图色阶使用
  `vmin=min(0, nanmin)` / `vmax=max(0, nanmax)` 并标注 0 线，避免负值被截断。
- 产物：
  - `results/html/compare_stencil_demo_small.html`（中文；3 策略、算子表、Energy/MMD 下三角热图）；
  - `results/html/compare_stencil_demo_large.html`（中文；3 策略、算子表、整模型门控）；
  - `results/stencil_demo/small/{energy_distance_heatmap.png,mmd2_heatmap.png}`。

### 18.3 验证

- `pytest`：`tests/test_consistency_metrics.py` 7 passed。
- `ruff` / `py_compile`：通过。
- 未改迁移内核/natal；未 commit/push。
- 残余：
  - Energy 与 MMD² 均使用无偏 U-statistic；p 为右尾置换；有限样本下 U 统计量可能出现小负值。
  - small R=50 仍属探索性；正式结论建议 R≥100。
  - large R=3 只展示曲线/算子级，不做多维检验。
  - CPU CSR 仍是 NumPy 镜像，尚未与 natal Rust CPU CSR 交叉核对。

### 18.4 large ground GPU-only 运行准备（待批准后执行）

`compare_stencil_demo.py` 已支持通过 `--strategies` 只选 GPU 后端，并可用 `--name` 区分输出：

```bash
# 先为同一大场生成双后端算子级对照（reference 用 gpu_stencil）
python scripts/operator_consistency.py \
    --configs large --name large_ground \
    --strategies gpu_stencil,rust_stencil --reference gpu_stencil \
    --arena <N> --kernel-size <K> --avd <A> --reps <R> \
    --out results/operator_consistency_gpu_only.json

# 再生成大场整模型 HTML（不构建/不运行 CPU CSR）
python scripts/compare_stencil_demo.py \
    --configs large --name large_ground \
    --strategies gpu_stencil,rust_stencil \
    --arena <N> --kernel-size <K> --avd <A> --reps <R> --ticks <T> \
    --operator-json results/operator_consistency_gpu_only.json
```

- 无 `cpu` 时不会构建 CSR、不运行 CPU 迁移；算子表只比较 `rust_stencil vs gpu_stencil`。
- 整模型 Energy/MMD 为两策略一对；热图为 2×2（对角线 self-split，下三角跨策略）。
- 输出名由 `--name` 决定（如 `large_ground`），避免覆盖现有 large 结果。
- 若 `R >= 30` 做整模型置换检验；否则按既有门控跳过。

### 18.5 large ground GPU-only 结果（R=100）

配置：`large_ground` = 31²/k11/avd1.5、100 ticks、rate=0.5；仅
`gpu_stencil`（CuPy）与 `rust_stencil`，不运行 CPU CSR。

**算子级（rust vs gpu_stencil，R=100）**

- 平均相对差最大 `4.07e-8`；均值 |Δ|>3SE 比例 0；
- 方差比中位 `1.00000019`，bootstrap 95% CI `[0.9810, 1.0192]`；
- lag 协方差最大/平均绝对差 `2.09e-6 / 4.07e-7`；
- 总量守恒误差 `1.33e-4`；负值比例 0。

**整模型（R=100）**

| 策略 | wall / migration (s/rep) | 总实际耗时 (s) | 覆盖 | 总量 mean |
|---|---|---|---|---|
| gpu_stencil（CuPy） | 0.217 / 0.0367 | 21.690 | 961/961 | 201983.13 |
| rust_stencil | 0.220 / 0.0540 | 22.002 | 961/961 | 201983.46 |

- 特征 25 → 保留 21；Energy Distance 观测 `-0.0365`，置换 p=`0.984`；
  MMD² 观测 `-0.00369`，p=`0.981`；
- self-split 均值：Energy gpu `-0.0153`、rust `-0.0040`；MMD² gpu `0.00182`、rust `0.000152`；
- 同分布原假设下未检测到显著差异；p>0.05 不等于分布完全相同。

**产物**

- `results/operator_consistency_gpu_only.json`
- `results/stencil_demo/large_ground/`（summary、series、热图、曲线）
- `results/html/compare_stencil_demo_large_ground.html`
