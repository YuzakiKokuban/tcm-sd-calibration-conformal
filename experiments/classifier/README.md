# 4B 分类、校准与不确定性链路

在 `F:\TCM-SD` 使用现有 Windows 环境：

```powershell
.\.venv-train27\Scripts\python.exe -u experiments/classifier/run.py --config configs/qwen35_4b_classifier.json
```

运行固定预算的真实数据工程试验：Train 256 条，覆盖训练标签表全部 148 类；64 次更新，每次累积 4 条。Validation 32 条只评估，不用于本轮选择模型或参数；温度校准与共形校准各 64 条，来自不同冻结角色。官方 Test 和隔离记录不打开。序列上限 256，截断病例文本但保留输入模板。输入不含参考标签，只使用作者主诉、病史，不做未经确认的四诊拆分。

模型输出为最后有效输入 token 的隐状态，经 148 维 FP32 分类头得到 logits。NF4 基座保持冻结，q/v LoRA 与分类头共同训练。每步验证两者梯度均有限且非零，结束验证两者参数实际改变。原来的生成式试训适配器不作为此次初始化。

`data/private/classifier-runs/` 下每轮新建独立目录：

- `status.json`、`steps.json`、环境、输入截断汇总及配置。
- `selection.json`：受控的开发源行选择；只留在私有目录。
- `development_scores.npz`：三个评分角色的全类别 logits 与参考坐标；不用于更新模型。
- `validation_predictions.npz`：32 行 × 148 类分数和校准概率、完整排序、共形成员矩阵、熵与复核标记。
- `metrics.json`：随机分类头参考、训练后分类指标、校准前后概率指标、集合覆盖率与大小、风险-保留量曲线。
- `bundle/`：LoRA、分类头、标签表、温度、共形阈值、推理配置与文件哈希。运行中清空并从磁盘重载全部训练参数，再检查完整验证批次的 logits、概率、排序和集合一致。

独立进程推理：

```powershell
.\.venv-train27\Scripts\python.exe -u experiments/classifier/predict.py --bundle <运行目录>/bundle --input <本地病例JSONL路径> --output <data/private下的新JSONL路径>
```

输入每行为 `{"chief_complaint":"主诉文本","description":"病史文本"}`，也可用已按相同格式组合的 `text`。不需要参考标签。每行输出全部 148 个 `class_scores`、`probabilities`、完整 `class_order`、Top-3、预测集合、熵和 `needs_review`。类别坐标在 bundle 的 `labels.json`，其哈希随输出记录。控制台不展示病例及逐例预测。

`needs_review` 的预设规则是预测集合大小不为 1，包含空集合和多元素集合。该规则不检测分布外病例，也不承诺单元素集合必然正确。共形使用 `1-p(y|x)` 及有限样本顺序统计量，集合不被强制裁成 Top-3。

本次小规模数据只验证流程，不能作为充分训练、最终准确率或跨医院覆盖保证。随机分类头参考也不代表未微调 Qwen 的生成式辨证能力。正式实验仍需扩大训练、预设模型选择协议、报告足够规模的独立评估、长尾表现和输入时间边界限制。

测试：

```powershell
$env:PYTHONPATH = 'src'
.\.venv-train27\Scripts\python.exe -m unittest discover -s tests -v
```

依赖快照见 `requirements.windows.lock.txt`。新增 NumPy/SciPy/scikit-learn 依赖用于复用项目已有校准与指标代码；没有修改系统驱动或基础 Python。
