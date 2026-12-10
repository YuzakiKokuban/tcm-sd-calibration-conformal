# TCM-SD 英文 SCI 论文冲刺执行计划（v1.0）

- **制定与批准日期**：2026-12-08
- **目标定位**：0 版面费（Subscription 传统订阅模式）英文医学信息学 SCI 期刊（*IJMI* / *JBI* / *CMPB* / *AIIM* 阶梯投递）+ 安徽中医药大学大创立项与导师对接
- **硬件基准**：本机单卡 RTX 5080 (16GB VRAM) + 32GB RAM（Windows 11，100% 本地可复现闭环）
- **隐私与测试红线**：严禁打印或外传任何病例原文与患者标识；在阶段 4 预注册封盘前严格保持 `official_test_read=false`。

---

## 1. 论文定位与核心科学贡献

- **英文工作题目**：
  *Calibrated Probability Ranking and Adaptive Conformal Prediction Sets for Traditional Chinese Medicine Syndrome Differentiation: Model Paradigms, Homologous Scaling, and Selective Clinical Review*
- **中文对照题目**：
  《面向中医临床文本的证候概率校准与自适应共形预测集合：模型范式、同源规模效应与选择性临床复核研究》
- **核心论点**：
  1. **临床输入完整性优先于盲目改权重或混入异质语料**：在严格传递去重隔离的 148 类长尾证候基准上，纳入 `detection` 检诊字段并消除序列截断（3072 token）带来显著分类与校准增益，而单纯温和类别加权或直接混入跨专科针灸医案（TriCM-DF）均未产生统计显著的净提升。
  2. **三代范式与同源四尺度（0.8B–9B）受控对照**：在完全一致的冻结角色与双校准协议下，横跨稀疏线性（TF-IDF + SGD Logistic / LinearSVC）、双向预训练编码器（~100M）与同源量化大模型（Qwen3.5-0.8B / 2B / 4B / 9B），量化精度、长尾表现、概率可靠性与单卡 16GB 资源消耗的帕累托前沿。
  3. **面向中医分诊与辨证施护安全的不确定性闭环**：结合独立温度缩放、长尾自适应共形预测（THR vs APS vs RAPS）与集合大小触发的选择性人工复核（AURC），解决极端长尾与近义证候混淆下的高置信度误判风险。

---

## 2. 锁定实验矩阵

### 2.1 冻结数据角色（纯 TCM-SD 主线）
- 归档 SHA-256：`154967d4f44852ae3acc48dfc556da8ce7215aa17d1a6821764f0db61bc4c81a`
- 划分清单 SHA-256：`908a85a8677a00ed0a28f9b4618896f08e5fbd58b482ff3e7e10cd58b40814a4`
- 角色规模：`Train` 34,526（148 类）| `Validation` 5,914（5,334 连通组）| `calibration_temperature` 2,852 | `calibration_conformal` 2,865 | `quarantined` 2,509 | `Official Test` 5,486（封存至阶段 4）。

### 2.2 模型对照清单
1. **经验先验参照**：训练集类别频率先验（已完成）。
2. **第一代（稀疏线性基线）**：字符 1–3 gram TF-IDF + `SGD Logistic` / `LinearSVC`
   - 输入 A（`chief_complaint + description`）：已完成（`data/private/baseline-runs/tfidf-20261206T035803.863226Z`）；
   - 输入 B（`chief_complaint + description + detection`）：阶段 1 补齐（`configs/baseline_detection.json`）。
3. **第二代（双向预训练编码器，~100M）**：经本地核验权重哈希与许可后的 `ZY-BERT` 或 `hfl/chinese-roberta-wwm-ext`（输入 `chief_complaint + description + detection`，标注 512 位置上限截断/首尾保留策略，阶段 2 补齐）。
4. **第三代（同源量化大模型，NF4 + `q/v` LoRA r=8, α=16 + FP32 148 类线性头，`detection + 3072` 零截断，3 epochs = 12,948 步）**：
   - `Qwen3.5-0.8B`（`configs/qwen35_08b_detection_3072.json`，阶段 2 补齐）
   - `Qwen3.5-2B`（`configs/qwen35_2b_detection_3072.json`，阶段 2 补齐）
   - `Qwen3.5-4B`（`configs/qwen35_4b_detection_3072.json`，**已完成**：`qwen35-4b-detection3072-20261207T014144.566882Z`）
   - `Qwen3.5-9B`（`configs/qwen35_9b_detection_3072.json`，`fla-micro1`，阶段 3 补齐；原暂停的 `qwen35-9b-tricm-20261208` 保留归档备查）

### 2.3 受控消融、长尾共形与敏感性分析
- **输入完整性消融**：`cc+desc (512)` vs `cc+desc+detection (3072)`（4B 已完成，配合 TF-IDF 同对消融）。
- **长尾加权消融**：`4B 原始 CE` vs `4B 逆平方根截断加权 CE`（已完成，见 `reports/longtail_4b_comparison.md`）。
- **自适应共形预测（THR vs APS vs RAPS）**：保持 `calibration_conformal` 独立计算有限样本分位数（$\alpha = 0.10$），对比总体集合效率与四档训练频次层（`1–20`, `21–100`, `101–500`, `501+`）经验覆盖率。
- **跨源混训与分布偏移探针（TriCM-DF，3,482 例）**：
  - 混训消融：`4B 纯 TCM-SD` vs `4B + TriCM-DF`（均已完成）；
  - 跨专科偏移重校准探针：在作者声明的探索性针灸病案集上测试冻结模型的零样本校准退化与分组重校准恢复（严格按 `manifest.json` 披露来源边界，不作临床金标准测试集）。
- **诊断时间边界敏感性分析**：在评估集上剔除含疑似诊后结论词（如“诊断为”等预定义词表）的记录后复算核心指标，零重训检验结论稳健性。

---

## 3. 五阶段推进里程碑

1. **阶段 1（协议冻结、自适应共形实现与同口径线性基线）**：完成 `SCI_PREREGISTRATION.md`、`APS/RAPS` 代码与单元测试、4B 验证集长尾共形与泄漏敏感性分析，运行 `baseline_detection.json`。
2. **阶段 2（轻量 GPU 梯队）**：完成双向编码器基线、`Qwen3.5-0.8B` 与 `Qwen3.5-2B` 全量训练及独立双校准 bundle 冻结。
3. **阶段 3（9B 规模收官与跨源偏移探针）**：完成纯 TCM-SD `Qwen3.5-9B` 全量训练及 `TriCM-DF` 跨源偏移重校准实验。
4. **阶段 4（预注册封盘与官方 `test.json` 一次性盲测）**：锁定全部 bundle SHA-256 后，对官方 5,486 例有答案测试集做唯一一次盲测并计算连通组配对 Bootstrap 与 Holm 校正结果。
5. **阶段 5（图表生成、英文手稿撰写与大创简报）**：产出 5 表 6 图、TRIPOD+AI 核对表、完整英文初稿及 2 页校内导师沟通简报。
