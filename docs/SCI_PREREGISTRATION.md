# SCI 预注册统计与实验锁定协议（Pre-Registration Protocol）

- **协议版本**：v1.0（在任何官方 `test.json` 下载或读取前锁定）
- **锁定日期**：2026-12-08
- **适用范围**：TCM-SD 闭集 148 类单参考证候概率排序、校准、自适应共形预测与选择性人工复核研究

---

## 1. 数据完整性与封存红线

1. **开发数据与划分哈希**：
   - `TCM_SD_train_dev.zip` SHA-256: `154967d4f44852ae3acc48dfc556da8ce7215aa17d1a6821764f0db61bc4c81a`
   - `development_split.jsonl` SHA-256: `908a85a8677a00ed0a28f9b4618896f08e5fbd58b482ff3e7e10cd58b40814a4`
2. **连通去重与角色隔离**：
   - 按非空规范化 `user_id` 及规范化 `chief_complaint + "\n" + description` 构建无向连通图；凡与官方无答案测试索引（`test_no_answer.json`, 5,486 例）同连通分量的 2,509 条开发记录均置于 `quarantined` 角色，永不进入训练、验证或校准。
   - 四个冻结开发角色严格互斥：`train` (34,526)、`validation` (5,914，含 5,334 个连通组)、`calibration_temperature` (2,852)、`calibration_conformal` (2,865)。
3. **一次性测试集解锁条件（Unblinding Gate）**：
   - 仅当全部候选模型的权重、选模结果、温度参数 $T$、共形分位数阈值 $\hat{q}$ 及代码单元测试全部冻结并记录 SHA-256 清单后，方可引入官方有答案 `test.json`（5,486 例）执行单次推理评估。
   - 解锁前须先校验有答案 `test.json` 与 `test_no_answer.json` 的记录顺序及输入文本哈希一致，并确认与开发角色零精确连通。解锁后任何修改均须显式标注为事后探索分析（Post-hoc Exploratory Analysis）。

---

## 2. 候选模型族与选模规则（Model Selection Rules）

所有模型在 `train` (34,526) 上拟合参数，标签坐标系固定为 `train` 提取的 148 个字典序证候类：

1. **Empirical Prior**：训练集经验类别频率对数先验。
2. **TF-IDF + SGD Logistic / LinearSVC**：字符 1–3 gram，`min_df=2`, `sublinear_tf=True`, `float32`；按预设网格（`sgd_alpha in {1e-6, 1e-5, 1e-4, 1e-3}`, `C in {0.1, 1.0, 10.0}`）在 `validation` 上按 **Accuracy** 选择，平手保留正则更强/较小网格值（与既有代码 `src/tcm_sd_lab/baselines/linear.py` 一致并显式披露）。
3. **双向预训练编码器基线（~100M）**：采用公开可核验哈希与开源许可的中文/中医编码器（优先核验 `ZY-BERT`，若不可得或受限则采用 `hfl/chinese-roberta-wwm-ext`），接 FP32 148 类分类头，受限于原生 512 位置编码预算，每个完整 epoch 在 `validation` 上按 **Macro-F1**（近似平手 `min_delta=1e-4` 看未校准 NLL）选择最佳检查点。
4. **同源量化大模型族（`Qwen3.5-0.8B`, `2B`, `4B`, `9B`）**：NF4 量化基座 + `q_proj/v_proj` LoRA (`rank=8, alpha=16`) + 最后有效输入 token 接 FP32 148 类线性头；主输入为 `chief_complaint + description + detection`，`max_sequence_length=3072`（零截断），有效 batch size = 8（`micro_batch * grad_accum = 8`），`lr_lora=1e-4`, `lr_head=5e-4`，预热 200 步余弦衰减，3 epochs（12,948 步）；每完整 epoch 在 `validation` 上按 **Macro-F1**（平手看未校准 NLL）选模。

---

## 3. 独立概率校准与共形预测协议

1. **温度缩放（Temperature Scaling）**：
   - 仅使用最佳冻结检查点在 `calibration_temperature` (`n=2,852`) 上的 logits 最小化交叉熵拟合标量温度 $T > 0$。SVM 原始决策分数不作为未校准概率报告，仅评价其温度缩放后的概率与排序。
2. **共形预测集合（Split Conformal Prediction，$\alpha = 0.10$）**：
   - 统一在 `calibration_conformal` (`n=2,865`) 上按有限样本顺序统计量 $k = \lceil (n + 1)(1 - \alpha) \rceil = 2580$ 计算非符合度阈值 $\hat{q}$：
     - **THR (`lac`)**：$s_{\text{THR}}(x, y) = 1 - \hat{p}_T(y \mid x)$。
     - **APS**：按校准后概率降序排列（平分按稳定类别索引打破），令 $E(x, y)$ 为排在类别 $y$ 之前的严格累积概率，确定性模式（临床可复现同输入同输出，$u=1$）为 $s_{\text{APS}}(x, y) = E(x, y) + \hat{p}_T(y \mid x)$；随机化精确覆盖对照模式采用独立同分布 $U_i \sim \text{Uniform}(0, 1)$（固定种子初始化生成器且校准集与评估集独立顺序抽样）：$s_{\text{APS-rand}}(x, y, U_i) = E(x, y) + U_i \hat{p}_T(y \mid x)$。
     - **RAPS**：引入尾部排名惩罚 $(k_{\text{reg}}, \lambda)$，确定性模式 $s_{\text{RAPS}}(x, y) = E(x, y) + \hat{p}_T(y \mid x) + \lambda \max(0, r(x, y) - k_{\text{reg}})$（随机化模式对第 $r$ 步长 $\hat{p}_T + \lambda \mathbb{I}[r > k_{\text{reg}}]$ 乘 $U_i$）。
   - **RAPS 超参防泄漏规定**：$(k_{\text{reg}}, \lambda)$ 仅允许在 `calibration_temperature` (`n=2,852`) 上通过预设折内交叉/二分网格（$k_{\text{reg}} \in \{1, 2, 3, 5\}$, $\lambda \in \{0.001, 0.005, 0.01, 0.02, 0.05\}$）按“满足目标经验覆盖下平均集合最小（并在低频层不劣于 THR）”选定，**严禁在 `calibration_conformal`、`validation` 或 `test` 上调优 $(k_{\text{reg}}, \lambda)$**。
   - **主报告约定**：临床主表默认采用**确定性（非随机化，$u=1$）**共形集合以保证相同病历输入产生 100% 确定性的临床候选集；随机化模式（$U \sim \text{Uniform}(0,1)$）作为理论精确边际覆盖对照在附表中并列报告。

---

## 4. 统计推断与多重比较控制

1. **主要终点（Co-primary Endpoints）**：
   - 判别表现：**Macro-F1**（按全部 148 个训练类别计算，双零支持类记 0）；
   - 概率质量：**校准后 NLL**（Negative Log-Likelihood）。
2. **次要终点**：Accuracy、Weighted-F1、Top-3/5 Accuracy、MRR、Brier、ECE（10 等宽桶）、classwise ECE、共形边际覆盖率、平均集合大小、四档训练频次层（`1–20`, `21–100`, `101–500`, `501+`）层内 Accuracy 与层内经验覆盖率、选择性分类 AURC 及集合大小 $\neq 1$ 触发复核比例、训练/推理资源消耗。
3. **重采样与多重比较校正**：
   - 所有区间与两模型差异均采用按患者/文本连通组有放回抽样的**配对百分位 Bootstrap**（`repetitions=2000`, `seed=2026`，95% CI）。
   - 预注册主确证比较族（在 Official Test 上对 Holm-Bonferroni 逐步校正族内 $p$ 值，或并列报告未校正与 Holm 校正双侧配对 Bootstrap $p$ 值）：
     - **族 F1（范式对比，同 `detection` 输入）**：`Qwen3.5-4B` vs `LinearSVC`、`Qwen3.5-4B` vs `SGD Logistic`、`Qwen3.5-4B` vs `Encoder (~100M)`；
     - **族 F2（同源规模相邻阶梯，纯 TCM-SD `detection+3072`）**：`2B vs 0.8B`、`4B vs 2B`、`9B vs 4B`；
     - **族 F3（临床输入完整性消融）**：`4B (cc+desc+detection, 3072)` vs `4B (cc+desc, 512)`，以及 `TF-IDF (cc+desc+detection)` vs `TF-IDF (cc+desc)`。

---

## 5. 预设敏感性与探索性边界分析

1. **疑似诊后表述剔除敏感性分析**：在不重训模型的前提下，筛查输入文本中含有显式诊断结论提示词（`诊断为`、`确诊为`、`中医诊断`、`西医诊断`、`证属`、`辨证为`）的评估样本，分别报告全集指标与“无疑似诊断结论词净子集”指标，量化潜在时间边界泄漏对模型排序和校准的影响上限。
2. **跨专科分布偏移探针（`TriCM-DF`）**：明确披露 `Shutcm-TCME/TriCMDF`（3,482 例准入映射记录）为作者声明的探索性针灸经验病案，仅用于检验冻结模型在跨专科文本分布下的校准偏移与小样本重校准恢复特性，不作为临床有效性或独立测试集金标准证据。
