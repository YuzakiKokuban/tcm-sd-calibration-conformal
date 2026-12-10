# 全量训练与监控

2026-12-05：Qwen3.5-4B 全量数据 QLoRA 已从 step 7,158 以 `fla-micro4` 正式恢复，并完成全部 3 epochs、12,948 次更新、最佳模型冻结和独立校准。此前运行因可用系统 RAM 约 1 GiB 停止。训练集 34,526 条、验证集 5,914 条；两份校准集与官方测试集保持独立。

- WebUI：http://127.0.0.1:6006/ 。已核验 HTTP、真实训练 loss、步数及数据量标量可读。
- 中文 TUI：在项目目录执行 `.\.venv-train27\Scripts\python.exe experiments/classifier/monitor.py`。关闭面板不停止训练。
- 配置：`configs/qwen35_4b_full.json`；实时聚合状态：`data/private/full-runs/qwen35-4b-full-20261204/progress.json`。
- 后台日志：运行目录中的 `accelerated-resume.stdout.log` 与 `accelerated-resume.stderr.log`；历史日志保留原名。

最多 3 epochs，每个 epoch 4,316 次更新，共最多 12,948 次。正式 `fla-micro4` 使用 FLA 0.6.1、训练 micro-batch 4、动态右侧 padding、SDPA 和梯度检查点；每个优化器更新仍为 8 条，最后不足一批按实际条数加权，逐条评分保持不变。FlashAttention 未启用。序列上限 512；训练 1,465 条、验证 266 条输入发生截断。LoRA/head 学习率上限 1e-4 / 5e-4，预热 200 步后余弦衰减；分类头重新小幅初始化，不使用塌缩短程模型的权重。

每个完整 epoch 后评估全部验证集，按 Macro-F1 选模，近似平手比较 NLL；patience 2、min_delta 1e-4。最佳模型冻结后，再做完整独立校准。首个 epoch 结束前没有验证准确率或 Macro-F1。

每 10 步保存检查点，包含 LoRA、分类头、优化器、调度器、随机状态与数据游标，保留最近 3 个与最佳检查点。已实际完成 step 2 / samples 16 的暂停恢复验证，并在后台继续更新。恢复时核验来源、配置、类别表与检查点 SHA-256，OS 独占锁防止重复续训。

需要恢复时使用运行目录的冻结配置：

```powershell
$env:PYTHONPATH = "$PWD\experiments\kernel-probe\site"
.\.venv-train27\Scripts\python.exe -u experiments/classifier/full_run.py --config data/private/full-runs/qwen35-4b-full-20261204/config.json --run-dir data/private/full-runs/qwen35-4b-full-20261204 --resume --runtime-profile fla-micro4
```

恢复必须显式选择 profile。运行策略与版本存于 `runtime_acceleration.json`；每次实际来源检查点及哈希分别存于 `launches/`。批量评分探针未通过数值一致性门槛，正式验证和校准仍逐条进行。

当前运行已完成，不要重复启动或续训。历史运行若需在停止后恢复，电脑重启会终止进程，需手动恢复。训练期间临时阻止自动系统睡眠，退出时已释放；屏幕可关闭。

16 项单元测试已通过。加速路径先在同源副本完成独立和组合 A/B；六步组合对照均通过 loss 与梯度门槛，最终副本完成连续两次恢复。两轮独立只读审查在修复后允许正式续训。非阻断限制：异常回滚后原始 history.jsonl 可能保留未持久化尾部的重复步；TensorBoard 已 purge，不影响模型续训。本次有序恢复不触发该问题。

WebUI 沿用 TensorBoard，按用户要求不新增中文 Web 面板。训练损失下降不代表辨证性能已经达标。

## 最终开发结果

最佳检查点为 `step-00012948-be69edaf`。Validation 5,914 条：Accuracy 81.0619%、Macro-F1 47.9685%、Top-3 92.1880%、Top-5 94.7920%，未校准 NLL 0.993128。

独立温度与共形校准后：NLL 0.773500、Brier 0.281938、ECE 0.016534；共形 alpha 0.1，经验覆盖率 90.4126%，平均集合大小 1.6381 类，温度 1.747665。校准改善和覆盖结果是当前开发来源上的观测，不是独立 Test 或临床有效性证据。

最终产物为 `final_development_metrics.json`、`validation_predictions.npz` 和 `bundle/`。已独立重算分类、校准、覆盖率与集合大小并核验 bundle 哈希；训练进程正常退出且无 `error.txt`。
