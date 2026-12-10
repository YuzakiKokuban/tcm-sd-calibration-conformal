# Qwen3.5-4B 本地真实数据短程试训

执行日期：2026-12-04。结果：**通过**。这是实际完成梯度训练与适配器保存、重载的工程试训，非完整数据集训练或正式辨证性能评估。

## 配置与输入

- Windows 原生 `.venv-train27`，RTX 5080；4B 官方快照 `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`。
- NF4 双重量化、BF16 计算；rank 8、alpha 16、q/v 适配器，917,504 个可训练参数；batch 1、累积 2、学习率 1e-4，10 次优化器更新。
- 从既有冻结 Train 角色固定种子 42 抽取 20 条真实记录；输入为主诉与病史，答案为发布参考证候。未读取验证、校准或测试病例。
- 序列上限 256，5/20 条输入被截断；完整保留参考答案，只计算答案 token 的损失。

## 实测结果

| 指标 | 值 |
| --- | ---: |
| 完成优化器更新 | 10 |
| 峰值 PyTorch 已分配显存 | 3.311 GiB |
| 峰值 PyTorch 保留显存 | 3.393 GiB |
| 每步耗时中位数 | 3.05 秒 |
| 更新循环总耗时 | 35.25 秒 |
| 含导入与加载的总耗时 | 187.83 秒 |
| 实际改变的 LoRA 张量 | 32 |
| 保存后重载并逐张量一致 | 通过 |

每步 loss 与梯度均有限，梯度非零。不同步骤使用不同病例，下列 loss 不能直接解读为泛化性能提高。

| 步数 | 答案 token loss | 耗时（秒） |
| --- | ---: | ---: |
| 1 | 1.00333 | 7.50 |
| 2 | 0.79486 | 2.97 |
| 3 | 1.10290 | 2.91 |
| 4 | 1.21534 | 3.02 |
| 5 | 0.42052 | 2.97 |
| 6 | 0.67172 | 3.02 |
| 7 | 0.33379 | 3.19 |
| 8 | 0.60061 | 3.30 |
| 9 | 1.68645 | 3.30 |
| 10 | 0.10351 | 3.09 |

## 文件与复现

- 私有运行目录：`data/private/training-runs/qwen35-4b-20261204T101535.825701Z/`。
- 适配器：`data/private/training-runs/qwen35-4b-20261204T101535.825701Z/adapter/`；`status.json`、`steps.json`、`config.json`、环境、输入汇总和适配器哈希均在运行目录。
- 训练入口：`experiments/train_small/train.py`；配置：`configs/qwen35_4b_pilot.json`。
- 复现：`.\.venv-train27\Scripts\python.exe -u experiments/train_small/train.py --config configs/qwen35_4b_pilot.json`，每次创建新目录。
- 3 项数据准备测试通过：冻结角色选择及哈希保护、长输入保留完整答案、预算不足时拒绝截断答案。

## 限制与项目设置变更

按用户要求删除 `docs/DATA_POLICY.md` 及加载器授权编号检查，清理当前预检与配置中的审批前置要求。此操作不改变源数据与模型的发布许可证，也不代表取得了新的审批文件。冻结数据角色与版本校验继续使用。

本轮仅验证可训练、可更新和可保存；未计算验证集 accuracy、Macro-F1、NLL 或共形覆盖率，未完成一轮全量训练。输入还没有临床时间边界复核，不能将训练 loss 当作无泄漏的研究结果。未安装 causal_conv1d / flash-linear-attention，实际使用 PyTorch 回退实现。PyTorch 显存指标不包含其他应用及全部驱动开销。

后续可在相同工程入口上扩大训练预算，并补充独立验证与早停；正式实验需区分本轮主诉/病史协议与四诊输入协议。

实现依据：[Transformers bitsandbytes](https://huggingface.co/docs/transformers/v5.2.0/quantization/bitsandbytes)、[PEFT 量化适配器](https://huggingface.co/docs/peft/developer_guides/quantization)，并以本地安装版本 API 为准。
