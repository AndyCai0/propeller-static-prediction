# PREREG_G18 —— 预注册：厂商公开几何（APC PE0）→ 实度 σ (solidity) 与 0.75R 弦长比 (chord ratio) → 推力

> 落盘时间：**2026-08-23 21:54 AEST**（早于本目录全部结果文件；文件系统时间戳为准）。
> 路径卡：`PATH_几何专项.md`、`PATH_L226.md`（均已落盘）。术语按 `01_论文路径线补充简报.md` §2：英文原词带括号；不用"金标准 / 铁规矩 / 裁决 / 族差距"。
> **本线全程不使用任何 LLM 答题**；纯程序（numpy / scipy / pandas），无 sklearn、无 torch。
> 🔴 只读 `notes/datasets/APC_official/PE0-FILES_WEB/` 的几何表；**同目录 `PERFILES_WEB/` 的任何文件一律不打开、不读、不进表、不进图。**

---

## 0. 问题一句话

L226 只用目录上的 D、p 建模，把误差归因于"几何差异"却从未把几何放进模型（`PATH_L226.md` §2）；几何专项与 G15 r3 证明**实测**实度 σ 与 c/R@0.75R 带着尺寸之外的大块信息（CT 误差 11.15% → 6.39%），但实测几何货架桨拿不到。
**本线问：厂商自己公开的设计几何（APC PE0）算出来的 σ、c/R@0.75R，能不能代替实测几何起同样的作用？**

## 1. 数据与口径（全部只读）

| 数据 | 路径 | 用法 |
|---|---|---|
| UIUC 静态实测（行级 RPM 点） | `notes/datasets/UIUC_propDB/UIUC-propDB/volume-*/data/*_static_*.txt` | 因变量 C_T、C_P → C_Q = C_P/2π（`规则/口径陷阱.md` §1，自推关系） |
| UIUC 实测几何 | 同上 `*_geom.txt`（`r/R  c/R  beta`） | r1 对照、r2 "加实测 σ" 臂 |
| APC PE0 设计几何 | `notes/datasets/APC_official/PE0-FILES_WEB/*.PE0`（453 个） | 只读 `STATION / CHORD / PITCH(QUOTED) / PITCH(LE-TE) / PITCH(PRATHER) / TWIST` 列与尾部 `RADIUS / HUBRAD / BLADES` |
| G15 折定义 | `notes/workflow_lab/2026-08-23_G15_series_surrogates/folds.csv`、`g15lib.py` | 只读；`grouped_folds` 逻辑复制、不 import |
| 清洗决定表 | `geometry_photo/geomlib.py` L22–L30 | 逐字复制 |
| APC 命名规则 | `APC_nomenclature_rev6_transcript.md`（官方 Nomenclature Rev 6 逐字转录） | r0 后缀 → 系列规则的唯一依据 |

几何口径（逐字沿用 `PATH_几何专项.md` §2）：
- **σ (solidity) = 2/π · ∫₀.₁₅^1.00 (c/R) d(r/R)**，梯形法，端点线性插值，不外插；BLADES = 2（匹配到的 PE0 文件须 `BLADES: 2`，否则剔除并报数）。
- **c/R@0.75R**：线性插值。
- PE0 的 r/R = STATION/RADIUS，c/R = CHORD/RADIUS（两列单位都是英寸，RADIUS 取文件尾 `RADIUS:` 字段）。
- UIUC 多份几何文件取**中位数**（逐特征）。
- 🔴 PE0 是**模具/设计几何、非实测**（文件头 `(MOLD) parting line datums`、`Simulation Date`；`APC_official/README.md`）。

## 2. 轮次（一轮只改一处）

### r0 对应表（UIUC `apc*` ↔ PE0 文件名）

**规则（可机判）**：
1. PE0 型号串 = 文件第 1 行第 1 个 token（如 `10x5E`）。按 `x` 切开：左 = 直径数字串；右 = 螺距数字串 + 后缀（第一个非数字字符起，含 `-`、括号）。
2. 直径 D_pe0 = 2 × `RADIUS`；螺距 P_pe0 = 把螺距数字串的每种小数点插法（`45` → 45 / 4.5 / 0.45）与 `max(PITCH(QUOTED))` 比，取最近的一种；直径数字串同法与 2×RADIUS 比。若最近解仍相差 >2%，记 `decode_flag`。
3. 后缀 → 系列（只认**精确**后缀，修饰符 W/N/NN/P/PN/LH/RH/-3/-4/括号一律不算同一系列，因为它们改弦宽、旋向或叶数）：`''` → Sport（UIUC `apcsp`）；`E` → Thin Electric（`apce`）；`SF` → Slow Flyer（`apcsf`）；`C` → Carbon（`apccf`）。UIUC `apcff` / `apc29ff`（Free Flight）在 Nomenclature 里**没有代码**，直接记"无对应规则"。
4. UIUC 桨：前缀以 `apc` 开头的 237 支主清单成员；D、P 按清洗决定表取。匹配条件：系列相同 **且** |D_uiuc − D_pe0| ≤ 0.05 in **且** |P_uiuc − P_pe0| ≤ 0.05 in。
5. 输出三张清单：一对一对上的、没对上的（含原因：系列无代码 / 该系列无此尺寸 / 只有带修饰符的版本）、一对多的（多个 PE0 同时满足）。另列"尺寸相同但系列不同"的信息行，不作匹配。
6. **跑前断言**：453 个文件全部可解析；匹配到的 PE0 全部 BLADES = 2。

### r1 交集核对（PE0 vs UIUC 实测几何）

对同时有 UIUC `_geom.txt` 且 r0 一对一对上的桨：
- 把 PE0 的 c/R 线性插值到 UIUC 网格 r/R = 0.15, 0.20, …, 1.00（18 站）；每站相对误差 (PE0 − UIUC)/UIUC；每支桨报**中位相对误差**（带符号）与**中位绝对相对误差**、两条曲线的 **Spearman ρ**；再报剔除 r/R ≥ 0.95 后的同三项（PE0 尖部弦长按模具收敛到 ~0，实测是切平的，预期尖部系统偏差）。
- σ 与 c/R@0.75R：跨桨 **中位相对误差**（PE0 对实测，带符号与绝对值）、**Spearman ρ**、Pearson r、各一个数。
- **判据 P1（"PE0 可用作实测几何的代理"）**：Spearman ρ(σ_PE0, σ_meas) ≥ 0.7 **且** c/R@0.75R 的跨桨中位绝对相对误差 ≤ 15%。不成立也继续 r2，但 REPORT 必须标"代理关系未达判据"。
- 扩展（不进判据）：PE0 `TWIST(DEG)` 在 0.75R 对 UIUC `beta`@0.75R 的同三项。

### r2 建模：把 PE0 的 σ、c/R@0.75R 喂给"只用尺寸"的单一模型

- **群体**：P_all = UIUC 全部 `apc*` 桨里 r0 一对一对上的；P_int = P_all 中有 UIUC 实测几何的。
- **统计单位**：行 = UIUC 静态文件的每个 RPM 点；误差按桨汇总（每支桨取其折外行的 |%err| 中位数），跨桨再取中位数——与 G15 同口径。
- **模型形式（最简单的对数线性，确定性 OLS，无随机种子）**：
  `log(y) = β0 + β1·log D + β2·log P + β3·(P/D) + β4·log10(n·D²) [+ β5·z]`，y ∈ {C_T, C_Q}；D、P 英寸，n = rev/s。
  z 为附加列：臂 S（无 z，只用尺寸）、臂 S+σ_meas（z = log σ_meas，只能在 P_int）、臂 S+σ_PE0（z = log σ_PE0）、臂 S+cR_PE0（z = log c/R@0.75R_PE0）、臂 S+σ_PE0+cR_PE0（两列，扩展）。**主判据用 log 变换的几何列**；原值列作敏感性。
- **折**：按标称尺寸格（`f"{D:g}x{P:g}"`）分组，`grouped_folds(groups, k=5, seed=31337)` 逻辑逐字复制自 `geomlib.py`（同 G15）；在各自群体上生成，并报与 `folds.csv` 重叠桨的折号一致支数（信息行，不作判据）。
- **指标**：每臂每目标的跨桨中位 |%err|（out-of-fold）；与臂 S 的配对差中位（同一批桨）、Wilcoxon 符号秩双侧 p、自助 95% 区间（2000 次重采样，seed 2711）、胜/负支数；并报本样本量的 MDE（成对差标准差 × 2.8 / √n，单侧 0.05、80% 功效的近似）。
- **对照**（同一批桨内）：P_int 上 S / S+σ_meas / S+σ_PE0 三臂；P_all 上 S / S+σ_PE0 / S+cR_PE0。
- **判据 P2（主假设）**：在 P_all 上，臂 S+σ_PE0 的 C_T 跨桨中位 |%err| 低于臂 S，Wilcoxon p < 0.05，**且**其改善量落在 r3 安慰剂经验零分布之外（低于安慰剂 10 个种子的最小中位 |%err|）。C_Q 同法单独判。
- **判据 P3（描述性，不检验）**：在 P_int 上，(S − S+σ_PE0) ÷ (S − S+σ_meas) ≥ 0.5（PE0 至少拿到实测几何一半的收益）。
- 物理域：对数模型预测恒为正，不需额外断言；但报 |%err| 的 p90 与最大值作旁证。

### r3 列数配平安慰剂（≥10 个种子）

- 臂 S + 一列确定性伪随机数 z ~ N(0,1)（`numpy.random.default_rng(seed)`，seed = 0…9，按桨生成、同一支桨各行同值——与真几何列"每桨一个常数"的结构配平）。
- 输出 10 个种子下 C_T / C_Q 的跨桨中位 |%err| 与配对差中位的范围；**判据见 P2**。
- 跑在 P_all（主）与 P_int（副）两个群体上。

### r4 起（扩展，每轮只改一处，直到连续三轮无新信息）

候选顺序：① 按系列拆（apce / apcsf / apcsp 各自报 S vs S+σ_PE0）；② 转速三分档；③ PE0 三种 PITCH 定义（QUOTED / LE-TE / PRATHER）在 0.75R 的值哪种与 UIUC 标称螺距最接近（中位相对误差）；④ 几何列换原值（不取 log）；⑤ 统计单位换成每桨一行（G13 口径）；⑥ 用 PE0 算全部六项几何（`SIX`）一起上；⑦ 把 UIUC 几何的 σ 与 PE0 的 σ 混用（实测优先、缺则 PE0）看覆盖率换精度。
"无新信息" = 该轮的主指标变动落在 r3 安慰剂范围内或该轮未产生新的可机判结论。

## 3. 什么算输

- P1 不成立：记"PE0 与实测几何的代理关系未达判据"，r2 仍跑，但 REPORT 不得写"厂商几何可代替实测"。
- P2 不成立（p ≥ 0.05 或落在安慰剂范围内）：记进"试过不行"——"PE0 算的 σ 不带尺寸之外的可用信息（在本样本量下）"，并报 MDE。
- 任何跑前断言失败：停、记、修数据读入后重跑，并在 RUNLOG 记"预注册修订 n"（只允许在无结果文件时）。

## 4. 复现

全部脚本确定性；`run_all.sh` 连跑两次，`out_*.json` / `*.csv` sha256 逐字节一致才算完成。

## 5. 不做的事

- 不读 PERFILES；不用 LLM；不改别线目录、`current/`、`交付物/41`、`项目/*`、`规则/*`。
- 不把 PE0 几何写成"实测"；不把 APC 的任何数字当 ground truth。
