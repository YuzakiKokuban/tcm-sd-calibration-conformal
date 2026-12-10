# Qwen3.5-4B 首轮训练准备

更新日期：2026-12-04。用户已要求删除数据政策等审批前置内容并先做本地试训。`docs/DATA_POLICY.md` 已删除，数据加载器不再要求授权编号，现有冻结划分、版本哈希、测试隔离、离线运行与病例内容不进入外部日志的工程设置保持启用。

## 本轮参数

运行配置为 [qwen35_4b_pilot.json](../configs/qwen35_4b_pilot.json)，训练入口为 `experiments/train_small/train.py`。Qwen3.5-4B 使用 NF4 双重量化及 BF16 计算，rank 8、q/v LoRA、学习率 1e-4、batch 1、梯度累积 2、序列上限 256、最多 10 次优化器更新，运行上限 30 分钟。只从冻结 Train 角色固定种子抽取 20 条，无放回抽样，不读取 Validation、Calibration 或官方 Test。草案副本已同步实际配置。

输入只使用作者原始主诉与病史，目标为原始 `norm_syndrome`。不编造四诊映射，不将参考标签或按其提取的知识拼入输入。截断仅缩减病例输入，保留完整答案与模板结束符；损失只计算答案部分。该探索性输入尚未做临床时间边界审查，训练 loss 不能用作无泄漏的研究证据。

## 验收与记录

先检查有限 loss、非零有限梯度及适配器实际变化，再保存适配器并从磁盘重载，逐张量校验。仅加载成功不算训练成功。记录位于 `data/private/training-runs/`，公开报告只保留聚合指标。实际执行结果另见 `qwen35_4b_training_pilot.md`。

单元测试命令：

```powershell
.\.venv-train27\Scripts\python.exe -m unittest discover -s tests -p test_pilot_data.py -v
```

运行命令：

```powershell
.\.venv-train27\Scripts\python.exe -u experiments/train_small/train.py --config configs/qwen35_4b_pilot.json
```
