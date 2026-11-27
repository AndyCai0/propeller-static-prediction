# PATH_L226 —— 路径卡（G18 专用切面）：它用的 APC 系列、目录参数、报的指标与页码

> **线**：G18。**来源**：本地 PDF
> `papers_litsweep/2020 - Analytical Model for the Performance Curves of a Family of Propellers - Cabeleira Dos Santos - L226.pdf`
> （12 页，MD5 `5f32549bbded1dde07b27f467fb59c58`，本线 pypdf 复算一致）。梳理卡 `papers_litsweep/notes/L226.md`（全文级）。
> **页码口径**：`p.N` = PDF 物理页；印刷页 = PDF 页 + 27。本卡全部引文由 pypdf 抽文本逐字核对；G14 线的 `PATH_L226.md` 已把它的 18 步全抄过一遍，本卡**只抄与 G18 相关的切面**，不重复 Eq.(7)–(13)。
> 落盘时间早于本目录任何 PREREG / 结果文件。

---

## 1. 它用的 APC 系列与桨

| 项 | 页 | 原文逐字 | 中文 |
|---|---|---|---|
| 系列 | p.2 | `The goal of this work is to develop a mathematical propeller performance model for a family of propellers, namely the Thin Electric Propellers of the brand APC.` | 只做 **APC Thin Electric** 一个产品系列（UIUC 前缀 `apce`；APC 型号后缀 `E`，见 `APC_nomenclature_rev6_transcript.md`）。 |
| UIUC 17 支 | p.7 | `verified with the measurements from UIUC (propellers with dimensions: 8x4, 8x6, 8x8, 9x4.5, 9x6, 9x7.5, 9x9, 10x5, 10x7, 11x5.5, 11x7, 11x8, 11x8.5, 11x10, 14x12, 17x12 and 19x12) [7]` | 17 支 = UIUC volume-1 的 `apce_*`（G14 r0 已核：集合完全相同）。 |
| UBI 10 支 | p.7 | `(propellers with dimensions: 7x4, 13x4, 13x10, 14x10, 15x6, 15x10, 16x10, 18x8, 20x8, 20x15)` | UBI 自测 10 支，同系列。 |
| 型号命名 | p.2 | `The propeller nomenclature for these propellers is a set of two numbers separated by an 'X', where the first number is the propeller diameter in inches and the second number is the propeller pitch in inches per revolution [6].` | 直径 × 螺距（英寸）；其参考文献 [6] 是 APC 官方 Nomenclature 文件（p.12：`APC Propeller Nomenclature. https://49u9ei2todm6vjegs45ceqp1-wpengine.netdnassl.com/wp-content/uploads/2019/01/APC-Propeller-Nomenclature.pdf (accessed: 07/01/2019)`）。 |

## 2. 它用的目录参数（自变量）

| 项 | 页 | 原文逐字 |
|---|---|---|
| 只有 D 与 p（+ 转速 N、进距比 J） | p.9 | `The equations of J_max, C_Pr0 and η_rmax are functions of D and p only in the form:` |
| 最终模型自变量 | p.10 | `To get the estimated values of C_P and η, in the form of two functions of four variables (advance ratio, propeller diameter, propeller pitch and propeller rotational speed), the following equations must be solved:` |
| 分组变量 | p.6（G14 卡已抄） | `The common variable in this case is the propeller pitch-to-diameter ratio, p/D.` |

🔴 **它没有用任何几何量**：全文 12 页 pypdf 检索 `chord` 0 次、`solidity` 0 次；`geometry` 只出现两次（p.2 引 Brandt & Selig 说效率随几何与尺寸变化；p.7 把 Table 2 的误差归因于 `the difference in the geometry between the propellers used to create the model and the samples studied at UBI`）。
→ **L226 把"几何差异"当作误差的解释，但从未把几何量放进模型。** 这正是 G18 要补的那一格：把厂商公开的几何表（PE0）算成 σ 与 c/R@0.75R 放进"只用 D、p"的模型里。

## 3. 它报的指标与页码

| 指标 | 页 | 原文逐字 / 数值 |
|---|---|---|
| 指标定义 | p.10 | `The relative error is then calculated for every point measured for each propeller and averaged to compute a mean relative error (MRE).` |
| Table 3 列名 | p.11 | `Propeller | C_P: MRE [%] | δmax [%] | σ | η: MRE [%] | δmax [%] | σ`（27 行 + `Average MRE` + `(total)` R² 两行） |
| Average MRE（C_P） | p.11 | **7.96**（η：10.13） |
| R²（C_P） | p.10–p.11 | **0.9717**（η：0.8595） |
| 逐支 MRE 极值（C_P） | p.10 | `the maximum value of the mean relative error for C_P is 21.27%`（17x12）／`for C_P it is 3.01%`（20x15） |
| 有效域 | p.9 | `valid for D ∈ [7, 20], p ∈ [4, 15] and p/D ∈ [0.4, 1]` |
| 域外代价（Table 2，第一版模型预测 UBI 10 支） | p.8 | C_P MRE：13x4 **756.07**、20x8 **734.89**、15x6 **354.43**、18x8 **234.84**；域内 13x10 **3.20**、14x10 **8.93** |

⚠️ Table 3 的 `σ` 列是**标准差**（p.11 表题 `standard deviation`），**不是实度**——本线全篇把实度写成 `σ (solidity)` 以免混淆。

## 4. 样本量与数据规模（我们跟它像不像）

| 项 | L226 | G18 |
|---|---|---|
| 系列 | 1（Thin Electric） | UIUC 里全部 `apc*` 前缀（实算，预计 6 个前缀）；并按系列拆 |
| 桨数 | 27（UIUC 17 + UBI 10） | UIUC `apc*` 静态桨（r0 实算）；有实测几何的交集更少 |
| 工况 | J 从 0 到 J_max | 只有 J = 0（本项目范围） |
| 因变量 | C_P、η（**无 C_T**） | C_T 与 C_Q（C_Q = C_P/2π，口径陷阱 §1） |
| 几何 | 无 | PE0 设计几何 → σ、c/R@0.75R |
| 验证 | 无留出/交叉验证（`PATH_L226.md`（G14）§5） | 按尺寸格分组的折外（out-of-fold） |

## 5. 它自己写的局限（只抄作者写的）

- p.10：`For other propeller sizes, the model should be used with caution.`
- p.7：`The values in Table 2 show that the model's prediction is not very accurate. This is due to the difference in the geometry between the propellers used to create the model and the samples studied at UBI.`
- p.10：`The procedure described, can be used in the future with new propeller data to increase its applicability to a wider range of propeller sizes.`
- 作者未写：任何几何量的定义或测量；UIUC 17 支取自哪一卷；不确定度。

## 6. 本线从它那里抄的东西

1. **系列口径**：Thin Electric = UIUC `apce` = APC 后缀 `E`——r0 对应表的第一条规则有文献先例。
2. **目录参数 = D、p（英寸）**，派生 p/D；本线"只用尺寸"的基线就是这三个数（+ 转速）。
3. **报表结构**：逐支 MRE + 全表 Average MRE + R²；域内/域外分栏（Table 2 的结构）。本线把"域"换成"系列"与"尺寸格"。
4. **术语**：`mean relative error (MRE)`、`family of propellers`、`analytical model`；**不用** gold standard / hold-out 等它没用的词（它也没用 train/test，本线用 out-of-fold 并注明来自几何专项）。
