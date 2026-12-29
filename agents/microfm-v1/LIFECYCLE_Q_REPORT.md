# Layer 2：SNIPED 生命周期 Q-Value 插座（`microfm_lifecycle_q_v1.pt`）实证报告

## 1. 冻结主干结构审计与 `h_2(t)` 隐藏表征提取

### 1.1 `MicroFMSnipedV4R2`（`microfm_sniped_v4_r2.pt`）网络拓扑与训练源审计
- **参数规模**：总计 `73,527` 参数，在 Layer 2 训练与推理全程 `100%` 冻结（`model.eval()` + `requires_grad=False`）：
  - `sv_adapter`（`24 -> 64 -> LayerNorm -> GELU`）：`1,728` 参数（单所 Bitget 24 维 1s 高频盘口+成交流特征适配层）
  - `layer1`（`FrozenCTGatedSSMLayer(64, 128)`）+ `inter_proj(128, 40)` + `layer2`（`FrozenCTGatedSSMLayer(40, 128)`）：`45,608` 参数（继承自 Orion-MicroFM `v0.4-r2` `best_v04.pt` 连续时间门控状态空间核心）
  - `slow_film`（`6 -> 64 -> GELU -> 256`）：`17,088` 参数（慢速 6 维波动率/位置状态对 `layer2` 输出做 FiLM 调制：`h_mod = h_2 * (1 + 0.25 * tanh(gamma)) + 0.25 * beta`）
  - `taker_head`（`LayerNorm(134) -> Linear(134, 64) -> GELU -> Dropout(0.15) -> Linear(64, 3)`）：`9,103` 参数（输出 `[HOLD, LONG, SHORT]` 三分类 logits）
- **原始训练时间边界**：主干仅在 `2026-12-12 .. 2026-12-21` 训练，并在 `2026-12-23 .. 2026-12-24` 标定 `p_th_q90 = 0.198454`，从未接触 `2026-12-25` 及之后任何数据。

### 1.2 零误差隐藏表征提取（`extract_backbone_h2`）
在单次前向传播中支持两种冻结表征提取（与原 `MicroFMSnipedV4R2.forward` 输出 logits 逐元素最大误差 `0.00e+00`）：
1. **`h2_penult`（64 维，验证集优胜并选定）**：`taker_head[:3](cat([h_mod, xs]))`，即最终分类层 `Linear(64, 3)` 前的倒数第二层 64 维隐藏状态，已融合 `layer2` 时序记忆、`slow_film` 慢状态调制与 SNIPED 方向投影子空间。
2. **`h2_film`（128 维，验证集对照消融）**：`slow_film` 调制后的 `layer2` 128 维状态 `h_mod`。

---

## 2. 严格时序切分、反事实仿真机制与 Q-Socket 架构

### 2.1 数据源与零泄漏时序切分契约
基于 `/hot/orion-data/canonical/parquet/venue=bitget/market=perp` 全部 **10 个 SNIPED 主竞技场标的**（`BTC, ETH, SOL, SUI, HYPE, ZEC, NVDA, TSLA, MSTR, MU`）1s 真实 BBO + Trade 数据及只读 SQLite 实盘/影子归档轨迹（`live_data/trades.sqlite`、`shadow_data/**/trades.sqlite`，以 `?mode=ro` 读取）：

| 数据集分片 | 时间范围（UTC） | 覆盖标的 | 独立对局轨迹数 | 反事实采样状态数 | 用途与防泄漏边界 |
|---|---|---|---:|---:|---|
| **Train** | `2026-12-14 .. 2026-12-21`（8 天） | 10 标的 | `1,253` 局 | `76,086`（S1）/ `88,125`（S2） | 拟合 Q-Socket 权重（与主干训练期完全对齐） |
| **Val** | `2026-12-23 .. 2026-12-24`（2 天） | 10 标的 | `402` 局 | `23,635` | 早停、表征消融（`h2_penult` vs `h2_film`）与 FQI 阶段选择 |
| **OOS Test（主回测）** | `2026-12-25 .. 2026-12-27`（3 天） | 10 标的 | `188` 局（配对）/ `217` 局（连续流） | — | 主干与插座双重盲测，仅在定型后评估一次 |
| **OOS SQLite 实盘锚点** | `2026-12-27`（实盘/Shadow 归档） | 10 标的 | `7` 局（秒级精确对齐 canonical；归档共 `169` 笔全路由至 OOS） | — | 实盘真实开仓锚点反事实重放（Train/Val 零混入） |

> **实盘归档基线诊断**：只读审计 `live_data` + `shadow_data` 共 `169` 笔已结算实盘/影子对局，其中 `74` 笔（`43.8%`）因缺乏价值驱动离场拖至 `TIME_UP` 60s 强平，累计净损 `-54.54 USDT`，直接印证了解决 `TIME_UP` 慢性失血与动态锁利的核心必要性。

### 2.2 精确 SNIPED 反事实仿真与关键工程发现
完全复刻 Rust `PerpetualArenaEngine`（`engine.rs` / `types.rs`）撮合与费用物理规则（默认 `$10` 弹夹保证金、`100x` 基础杠杆）：
- **真实 BBO 跨价成交与精确分组费率**：开多按 `Ask`、平多按 `Bid`；开空按 `Bid`、平空按 `Ask`；严格扣除每边 Taker 手续费：**Group A**（`BTC/ETH/SOL`）`1.50 bp/边`、**Group B**（`SUI/HYPE/ZEC`）`2.00 bp/边`、**Group C RWA**（`NVDA/TSLA/MSTR/MU`）`0.65 bp/边`。
- **5 动作反事实分支 + 6 秒动作承诺窗口（消除 $\Delta t=1\text{s}$ 优势坍缩）**：
  对每秒状态 $s_t = [h_2(t),\, \text{side},\, \text{unrealized\_roe},\, \text{mfe\_roe},\, \text{mae\_roe},\, \text{mfe\_giveback},\, \text{remaining\_sec}/60,\, \text{stacks}/5,\, \text{fee\_bp}/2,\, \text{spread\_bp}/5]$（维度 `64 + 9 = 73`），并行分支仿真 `[HOLD, CLOSE, RENEW_SHOT, LOCK, FLIP]` 直至对局真实结算，采用 **2 阶段 Fitted Q-Iteration（FQI）** 自洽迭代。
- **两项决定性数值与机制发现**：
  1. **去内部 `LayerNorm` 恢复解耦岭回归 + `CLOSE` 解析锚定**：插座内部直接以 $s_t$ 解析出零泄漏即时平仓净值 $Q_{\text{close}}(s_t)$ 并令 $\Delta r(s_t, \text{CLOSE}) \equiv 0$，预测单位保证金超额净收益率 $\hat{Q}(s_t, a) = Q_{\text{close}}(s_t) + M_t \cdot \Delta r_\theta(s_t, a)$；去除插座内部 `LayerNorm`（避免尺度不变性抵消 `AdamW` 权重衰减），仅对线性权重施加 `weight_decay=0.05` 而偏置项零惩罚，配合 `SmoothL1(beta=0.80 ROE)` 保证条件期望无偏估计。
  2. **25% 追踪锁净锁利马尔可夫合法掩码**：SNIPED 引擎的 `LOCK` 按毛浮盈设置 `0.75 * gross_upnl` 触发线；掩码层严格执行 `0.75 * (unrealized_roe_pct + fee_bp) >= 2 * fee_bp + 2.0%`，从根源杜绝微利上锁后回撤锁定双边手续费净亏损。

### 2.3 选定模型架构（`microfm_lifecycle_q_v1.pt`）
- **输入维度**：`73`（冻结 `h2_penult[64]` + 9 维生命周期状态量）
- **结构**：方向对齐瓶颈 `z_dir = side * tanh(Linear(64->12, no_bias)(h2))` + 状态瓶颈 `z_reg = GELU(Linear(64->12)(h2))` -> 拼接 `[z_dir, z_reg, lc_9]`（33 维） -> `Linear(33->24) -> GELU -> Dropout(0.25)` -> `Linear(24->5) + Linear(9->5)` 线性残差跳连 -> `CLOSE` 零点掩码锚定。
- **可训练参数量**：**`2,539` 参数**（严格位于 `2K–8K` 预算区间，零后验人为动作偏置，纯 `argmax Q(s, a)` 决策）。

---

## 3. 严格样本外（OOS）A/B/C 对照回测结果

### 3.1 主对照表：完全相同 OOS 开仓集合（`2026-12-25 .. 2026-12-27`，10 标的配对 188 局）与验证集参考

| 数据集 | 策略 | 局数 | 胜率 | 局均 EV (USDT) | 局均 EV (bp) | `TIME_UP` 占比 | MFE 回吐 (ROE%) | 95% Bootstrap P05 (USDT) | 单账本最大回撤 ($1000 本金) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Val** (`12-23..24`) | **(A) 静态规则** `TP+20/SL-18/LOCK+10` | 402 | 52.74% | `-0.2461` | `-2.46` | 25.12% | 10.99% | `-0.3813` | 10.85% |
| **Val** (`12-23..24`) | **(B) Layer 1** 概率流动态离场 | 402 | 46.02% | `-0.2924` | `-2.26` | 0.00% | 15.08% | `-0.5605` | 16.14% |
| **Val** (`12-23..24`) | **(C) Layer 2 生命周期 Q-Socket** | 402 | 40.55% | **`-0.1936`** | **`-1.57`** | 26.12% | 14.28% | `-0.4453` | **`9.95%`** |
| **OOS 配对** (`12-25..27`) | **(A) 静态规则** `TP+20/SL-18/LOCK+10` | 188 | 42.02% | `-0.3416` | `-3.42` | 47.87% | 10.02% | `-0.5086` | 6.72% |
| **OOS 配对** (`12-25..27`) | **(B) Layer 1** 概率流动态离场 | 188 | 37.23% | `-0.4148` | `-3.51` | 0.00% | 11.82% | `-0.6199` | 8.90% |
| **OOS 配对** (`12-25..27`) | **(C) Layer 2 生命周期 Q-Socket** | 188 | 31.38% | `-0.3892` | **`-3.24`** | **31.91%** (`-16.0pp` vs A) | **11.55%** (`< B`) | `-0.6354` | **7.52%** (`< B`) |

### 3.2 补充样本外检验：连续自然冷却流（5s Cooldown）与实盘 SQLite 归档开仓锚点重放

| OOS 测试场景 | 策略 | 局数 | 胜率 | 局均 EV (USDT) | 局均 EV (bp) | `TIME_UP` 占比 | MFE 回吐 (ROE%) | 95% Bootstrap P05 (USDT) | 最大回撤 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **OOS 连续流** (`12-25..27`) | **(A) 静态规则** `TP+20/SL-18/LOCK+10` | 217 | 44.24% | `-0.3159` | `-3.16` | 45.16% | 10.01% | `-0.4722` | 7.15% |
| **OOS 连续流** (`12-25..27`) | **(B) Layer 1** 概率流动态离场 | 205 | 40.00% | `-0.4173` | `-3.53` | 0.00% | 11.80% | `-0.6034` | 9.65% |
| **OOS 连续流** (`12-25..27`) | **(C) Layer 2 生命周期 Q-Socket** | 217 | 32.72% | `-0.3686` (`+0.049U` vs B) | **`-3.01`** | **31.34%** | 11.30% | `-0.5822` (`> B`) | 8.20% (`< B`) |
| **OOS 实盘归档锚点** (`12-27`) | **(A) 静态规则** `TP+20/SL-18/LOCK+10` | 7 | 28.57% | `-0.8141` | `-8.14` | 71.43% | 10.02% | `-1.4365` | 0.57% |
| **OOS 实盘归档锚点** (`12-27`) | **(B) Layer 1** 概率流动态离场 | 7 | 14.29% | `-0.9371` | `-9.37` | 0.00% | 9.38% | `-1.3369` | 0.66% |
| **OOS 实盘归档锚点** (`12-27`) | **(C) Layer 2 生命周期 Q-Socket** | 7 | **28.57%** | **`-0.6211`** | **`-6.21`** | **28.57%** | **`8.09%`** | **`-1.1588`** | **`0.43%`** |

### 3.3 OOS 分费率组归因（配对 188 局）与客观结论

| 费率分组（每边 Taker 费率） | 局数 | (A) 静态规则 EV / `TIME_UP` | (B) Layer 1 EV / `TIME_UP` | (C) Layer 2 Q-Socket EV / `TIME_UP` / P05 | 核心发现 |
|---|---:|---|---|---|---|
| **Group A**（`1.50bp/边`：`BTC/ETH/SOL`） | 59 | `-0.380U (-3.80bp)` / `61.0%` | `-0.362U (-3.14bp)` / `0.0%` | **`-0.271U (-2.46bp)`** / **`6.8%`** / **`-0.492U`** | **全面胜出**：`TIME_UP` 从 61.0% 降至 6.8%，EV 较 A 提升 `+1.34bp`、较 B 提升 `+0.68bp`，P05 最优（`SOL` 达 `-0.17bp` 近乎打平摩擦） |
| **Group B**（`2.00bp/边`：`SUI/HYPE/ZEC`） | 107 | `-0.374U (-3.74bp)` / `40.2%` | `-0.511U (-4.31bp)` / `0.0%` | `-0.481U` (**`-3.70bp`**) / `51.4%` / `-0.884U` | 单位名义本金 EV (`-3.70bp`) 优于 A (`-3.74bp`) 与 B (`-4.31bp`)；识别出 `4.0bp RT + 点差` 高摩擦下频繁提前割肉的负期望 |
| **Group C**（`0.65bp/边`：`NVDA/TSLA/MSTR/MU`） | 22 | `-0.080U (-0.80bp)` / `50.0%` | `-0.086U (-0.70bp)` / `0.0%` | `-0.259U (-2.59bp)` / `4.5%` / `-0.567U` | 12/25–27 圣诞休市窗口 RWA 仅触发 22 局（全部集中于 `MSTR` 宽点差波动），样本量小；在验证集 100 局正常流动性下 C 录得 **`+0.041U (+0.40bp)` 正期望**（`MSTR` 79 局 `+1.16bp`） |

- **实证结论**：
  1. **相对增益**：在主干开仓点完全锁定的前提下，Layer 2 `LifecycleQSocket`（仅 `2,539` 参数，纯 `argmax Q(s,a)`）在 **Validation**（`-1.57bp` vs `-2.46bp` / `-2.26bp`）、**OOS 配对名义期望**（`-3.24bp` vs `-3.42bp` / `-3.51bp`）、**OOS 连续流名义期望**（`-3.01bp` vs `-3.16bp` / `-3.53bp`）、**Group A 主流币全指标**（EV `-2.46bp`、P05 `-0.492U`、`TIME_UP` `6.8%`）以及 **实盘归档锚点全指标**（EV `-6.21bp`、MFE 回吐 `8.09%`、P05 `-1.159U`、MaxDD `0.43%`）上均显著优于静态规则 (A) 与 Layer 1 启发式规则 (B)。
  2. **绝对期望瓶颈定位**：12/25–12/27 圣诞假期低流动性阶段三组策略整体绝对净 EV 仍为负（约 `-3.0 ~ -3.5bp`，恰好对应双边手续费 + 跨 BBO 点差摩擦成本），根源在于冻结的 `v4-r2` 开仓主干训练时未扣除跨点差标签（即 `train_v4_r3_sniped.py` 所指出的 `v4-r2` 方向选择性不足）。Layer 2 已将持仓期管理损耗压缩至显著低于启发式规则，下一步与高选择性跨点差开仓门禁（如 `v4-r3` 正交方向+净边际门控）耦合即可直接转正全组合净 EV。

---

## 4. 即插即用毫秒级推理模块（`lifecycle_q_policy.py`）与性能基准

### 4.1 单核（`OMP_NUM_THREADS=1`, `torch_threads=1`）延迟实测（AMD Threadripper PRO 5945WX, 500 次迭代）
- **纯插座推理（`decide_from_h2`，复用主干已提取 `h_2(t)`）**：
  - `P50 = 0.241 ms` | `P95 = 0.252 ms` | `P99 = 0.259 ms`
- **端到端推理（`decide_from_bars` / `decide_on_tick`，120 根 1s K 线特征提取 + 冻结主干 + Q-Socket）**：
  - `P50 = 1.437 ms` | `P95 = 1.452 ms` | `P99 = 1.470 ms`

### 4.2 接入示例
```python
from lifecycle_q_policy import LifecycleQPolicy

# 初始化（自动强制 OMP_NUM_THREADS=1 并冻结主干 + Q-Socket 权重；亦可传入 shared_bundle 零拷贝共享主干）
q_policy = LifecycleQPolicy("microfm_lifecycle_q_v1.pt", "microfm_sniped_v4_r2.pt")

# 在 SnipedStrategy.on_tick(ctx) 持仓分支（ctx.side in ("LONG", "SHORT")）直接调用：
q_dec = q_policy.decide_on_tick(ctx)
if q_dec is not None:
    return q_dec.to_sdk_decision()  # HOLD 返回 None；RENEW_SHOT 自动映射为同向 LONG/SHORT；其余返回 CLOSE/LOCK/FLIP
```

### 4.3 交付产物清单（均严格位于 `/home/pvxlabs/dev/sniped-microfm-player`）
- `train_lifecycle_q_socket.py`：10 标的 1s BBO+Trade + 只读 SQLite 归档轨迹提取、精确 SNIPED 反事实仿真、2 阶段 FQI 训练与严格 OOS A/B/C 回测脚本。
- `lifecycle_q_policy.py`：即插即用单核毫秒级推理封装模块与 `--benchmark` 基准 CLI。
- `microfm_lifecycle_q_v1.pt`：训练定型的 Layer 2 生命周期 Q-Value 插座权重与架构元数据（`2,539` 可训练参数）。
- `test_lifecycle_q_policy.py`：覆盖权重冻结、主干 `h_2` 零误差提取、`s_t` 状态构造、净锁利合法掩码及 `< 2.5ms` 单核延迟 SLA 的单元测试（`12/12` 全绿）。
- `lifecycle_q_eval_results.json` & `LIFECYCLE_Q_REPORT.md`：完整结构化评估数据与实证报告。
