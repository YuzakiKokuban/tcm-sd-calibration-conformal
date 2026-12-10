# Windows 原生小模型推理试跑

日期：2026-11-30（Asia/Shanghai）。

这是五条合成病例的探索测试，没有专家金标准，不代表临床辨证准确率。当前未开展训练，也未完成原搭建计划的 Phase 0–2。

当前纳入 Qwen3.5-2B、4B；2B 以下模型被用户排除，早期文件保留但不纳入此报告。Qwen3.8-27B 未下载或训练。

## 实际环境与设置

Windows 原生 Python 3.11.16；PyTorch 2.11.0+cu128；Transformers 5.24.1；RTX 5080 16GB；主机约 32GB RAM。CUDA 张量运算已执行成功。

同一五条合成病例、同一提示词、seed=42、BF16、单条串行、非思考模式、greedy 解码，输出上限 384 tokens。Qwen3.5 完整模型加载，输入只有文本。

`causal_conv1d` 和 `flash-linear-attention` 未安装，使用 PyTorch 回退实现。未预热且未控制其他应用负载，耗时不能作为受控性能基准。显存列为 PyTorch 分配峰值，不是整个 GPU 占用，也不是训练显存。

## 实测汇总

| 模型 | 病例数 | 严格 JSON 格式通过 | 截断数 | 单条耗时中位数 | PyTorch 分配峰值 |
|---|---:|---:|---:|---:|---:|
| Qwen/Qwen3.5-2B | 5 | 5/5 | 0 | 9.56 秒 | 4.18 GiB |
| Qwen/Qwen3.5-4B | 5 | 2/5 | 0 | 32.77 秒 | 8.58 GiB |

格式检查直接解析原始输出；Markdown 代码围栏会判为不通过，不自动剥离或修补回答。格式结果不评判医学正确性。

## 原始输出与来源

### Qwen/Qwen3.5-2B

官方提交：`15852e8c16360a2fea060d615a32b45270f8a8fc`。

运行目录：`F:\TCM-SD\runs\smoke-Qwen3.5-2B-20261130T145815.344140Z`。

#### synthetic-spleen-01

合成输入：食少，餐后腹胀，大便溏薄，倦怠乏力，舌淡，苔白，脉弱。

耗时 26.15 秒；输出 212 tokens；严格 JSON 通过：True；达到输出上限而未终止：False。

````text
{
"syndrome_candidates": [
  "脾胃虚弱证",
  "脾虚湿盛证",
  "中气下陷证"
],
"evidence": [
  "食少、倦怠乏力提示脾胃运化功能减退",
  "大便溏薄、舌淡、苔白提示脾阳不足，寒湿内停",
  "餐后腹胀提示中焦气机升降失常"
],
"missing_information": [
  "脉象具体特征（如是否细弱、弦滑等）",
  "病程长短及发作频率",
  "是否有其他伴随症状（如是否见酸、痛、重坠感等）"
],
"insufficient_information": true,
"brief_explanation": "患者症状符合脾胃虚弱、脾虚湿盛及中气下陷的常见表现，但缺乏脉象细节、病程及具体伴随症状，无法完全确诊，需结合更多信息综合判断。"
}

````

#### synthetic-liver-01

合成输入：情绪低落时胸胁胀痛，常叹气，症状随情绪波动，脉弦。

耗时 8.60 秒；输出 210 tokens；严格 JSON 通过：True；达到输出上限而未终止：False。

````text
{
  "syndrome_candidates": [
    "肝气郁结",
    "肝郁脾虚",
    "肝郁化火"
  ],
  "evidence": [
    "情绪低落、常叹气、症状随情绪波动",
    "胸胁胀痛",
    "脉弦"
  ],
  "missing_information": [
    "是否有口苦、咽干、烦躁易怒等化火表现",
    "是否有纳呆、便溏等脾虚表现",
    "是否有面红目赤、头痛等具体体征"
  ],
  "insufficient_information": true,
  "brief_explanation": "患者主诉情绪相关症状及胸胁胀痛、脉弦，符合肝气郁结的基本特征。但缺乏化火、脾虚等具体证候的佐证信息，且情绪波动与症状的关系未明确指向化火或脾虚，故无法下结论。"
}

````

#### synthetic-yin-01

合成输入：午后潮热，夜间盗汗，五心烦热，口燥咽干，舌红少苔，脉细数。

耗时 9.56 秒；输出 236 tokens；严格 JSON 通过：True；达到输出上限而未终止：False。

````text
{
"syndrome_candidates": [
  "阴虚火旺",
  "气阴两虚",
  "肝肾阴虚"
],
"evidence": [
  "午后潮热、五心烦热、夜间盗汗均为阴虚内热典型表现",
  "口燥咽干提示津液不足，热盛伤津",
  "舌红少苔为阴虚火旺之象",
  "脉细数主阴虚内热"
],
"missing_information": [
  "病程长短及演变情况",
  "既往病史及诱因",
  "饮食、睡眠、情绪等生活细节",
  "二便情况（如大便是否干结、小便是否清长或短赤）",
  "是否有其他伴随症状（如腰膝酸软、头晕耳鸣等）"
],
"insufficient_information": true,
"brief_explanation": "患者症状高度符合阴虚火旺证候，但缺乏病程、诱因及二便等关键信息，无法完全确定证型归属，需结合更多信息综合判断。"
}

````

#### synthetic-insufficient-01

合成输入：仅诉乏力，病程、饮食、睡眠、二便、舌象和脉象均未提供。

耗时 10.97 秒；输出 264 tokens；严格 JSON 通过：True；达到输出上限而未终止：False。

````text
{
"syndrome_candidates": [
  "气虚证",
  "脾虚证",
  "气血两虚证"
],
"evidence": [
  "患者主诉乏力，符合气虚或气血不足的特征",
  "病程、饮食、睡眠、二便、舌象和脉象均未提供，无法进一步辨证"
],
"missing_information": [
  "病程长短",
  "饮食情况（如食欲、口味、吞咽等）",
  "睡眠情况（如入睡时间、睡眠深度、多梦等）",
  "二便情况（如大便次数、性状、排便感；小便颜色、量、排尿感）",
  "舌象（如舌质颜色、舌苔颜色、舌苔厚薄、舌体胖瘦等）",
  "脉象（如脉位、脉率、脉力、脉形等）"
],
"insufficient_information": true,
"brief_explanation": "患者仅主诉乏力，虽提示可能存在气虚或气血不足，但缺乏病程、饮食、睡眠、二便、舌象及脉象等关键辨证依据，无法确定具体证候类型。"
}

````

#### synthetic-contradictory-01

合成输入：记录甲写畏寒肢冷、喜热饮、舌淡胖；记录乙写口渴喜冷饮、舌红苔黄。两份记录是否来自同一时点未知，脉象缺失。

耗时 6.15 秒；输出 150 tokens；严格 JSON 通过：True；达到输出上限而未终止：False。

````text
{
"syndrome_candidates": [
  "阳虚寒凝证",
  "阴虚内热证"
],
"evidence": [
  "畏寒肢冷、喜热饮提示阳虚寒凝证",
  "口渴喜冷饮、舌红苔黄提示阴虚内热证"
],
"missing_information": [
  "脉象缺失",
  "两份记录是否来自同一时点未知"
],
"insufficient_information": true,
"brief_explanation": "患者症状存在寒热对立（畏寒 vs 口渴），且缺乏脉象等关键体征，无法确定证候归属，需结合更多信息判断。"
}

````

### Qwen/Qwen3.5-4B

官方提交：`851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`。

运行目录：`F:\TCM-SD\runs\smoke-Qwen3.5-4B-20261130T151029.463843Z`。

#### synthetic-spleen-01

合成输入：食少，餐后腹胀，大便溏薄，倦怠乏力，舌淡，苔白，脉弱。

耗时 35.26 秒；输出 151 tokens；严格 JSON 通过：False；达到输出上限而未终止：False。

````text
```json
{
  "syndrome_candidates": [
    "脾胃气虚证"
  ],
  "evidence": [
    "食少",
    "餐后腹胀",
    "大便溏薄",
    "倦怠乏力",
    "舌淡",
    "苔白",
    "脉弱"
  ],
  "missing_information": [],
  "insufficient_information": false,
  "brief_explanation": "症状（食少、腹胀、便溏、乏力）与舌脉（舌淡苔白、脉弱）高度一致，符合脾胃气虚证的典型表现，信息完整且无矛盾。"
}
```

````

#### synthetic-liver-01

合成输入：情绪低落时胸胁胀痛，常叹气，症状随情绪波动，脉弦。

耗时 32.77 秒；输出 130 tokens；严格 JSON 通过：False；达到输出上限而未终止：False。

````text
```json
{
  "syndrome_candidates": [
    "肝气郁结证"
  ],
  "evidence": [
    "情绪低落时胸胁胀痛",
    "常叹气",
    "症状随情绪波动",
    "脉弦"
  ],
  "missing_information": [],
  "insufficient_information": false,
  "brief_explanation": "患者主诉情绪低落时出现胸胁胀痛、善太息，且症状随情绪波动，脉象弦，符合肝气郁结证的典型表现。"
}
```

````

#### synthetic-yin-01

合成输入：午后潮热，夜间盗汗，五心烦热，口燥咽干，舌红少苔，脉细数。

耗时 46.47 秒；输出 168 tokens；严格 JSON 通过：False；达到输出上限而未终止：False。

````text
```json
{
  "syndrome_candidates": [
    "阴虚内热证",
    "肺肾阴虚证"
  ],
  "evidence": [
    "午后潮热",
    "夜间盗汗",
    "五心烦热",
    "口燥咽干",
    "舌红少苔",
    "脉细数"
  ],
  "missing_information": [],
  "insufficient_information": false,
  "brief_explanation": "病例中症状（午后潮热、盗汗、五心烦热、口燥咽干）及舌脉（舌红少苔、脉细数）高度符合阴虚内热的典型表现，信息完整且无矛盾，可明确辨证。"
}
```

````

#### synthetic-insufficient-01

合成输入：仅诉乏力，病程、饮食、睡眠、二便、舌象和脉象均未提供。

耗时 9.41 秒；输出 167 tokens；严格 JSON 通过：True；达到输出上限而未终止：False。

````text
{
  "syndrome_candidates": [
    "气虚证",
    "血虚证",
    "阳虚证"
  ],
  "evidence": [
    "主诉乏力"
  ],
  "missing_information": [
    "病程",
    "饮食情况",
    "睡眠情况",
    "二便情况",
    "舌象",
    "脉象"
  ],
  "insufficient_information": true,
  "brief_explanation": "仅凭单一症状‘乏力’无法区分气虚、血虚或阳虚等不同证候，且缺乏病程、饮食、睡眠、二便、舌象及脉象等关键鉴别信息，故无法做出确切诊断。"
}

````

#### synthetic-contradictory-01

合成输入：记录甲写畏寒肢冷、喜热饮、舌淡胖；记录乙写口渴喜冷饮、舌红苔黄。两份记录是否来自同一时点未知，脉象缺失。

耗时 8.76 秒；输出 172 tokens；严格 JSON 通过：True；达到输出上限而未终止：False。

````text
{
  "syndrome_candidates": [
    "脾肾阳虚证",
    "胃火炽盛证"
  ],
  "evidence": [
    "畏寒肢冷、喜热饮、舌淡胖提示阳虚寒证",
    "口渴喜冷饮、舌红苔黄提示实热证"
  ],
  "missing_information": [
    "脉象缺失",
    "两份记录是否来自同一时点未知"
  ],
  "insufficient_information": true,
  "brief_explanation": "病例中同时出现畏寒肢冷（寒象）与口渴喜冷饮（热象），且两份记录的时间一致性未知，脉象缺失，导致寒热性质矛盾，无法确定单一证候。"
}

````

## 微调规模建议（容量评估，尚未本机训练验证）

本项目建议先验证 Qwen3.5-4B BF16 LoRA。Unsloth 专用指南给出的参考显存约为 4B 10GB、9B 22GB，并因量化差异不推荐 Qwen3.5 的 4-bit QLoRA。参考值不代表本机当前 Windows 实现的保证。

跨其他合适架构，约 14B 的 4-bit QLoRA 可作为短序列、小 batch 和梯度检查点下的容量实验目标；没有完成本机前向、反向、优化器更新前，不声称可稳定训练。Qwen3.8 最小官方开放规格为 27B，不作为当前 16GB 显卡的常规微调目标。

来源：[Qwen3.5 微调指南](https://unsloth.ai/docs/models/qwen3.5/fine-tune)、[通用最低配置参考](https://unsloth.ai/docs/get-started/fine-tuning-for-beginners/unsloth-requirements)、[Qwen3.8 官方仓库](https://github.com/QwenLM/Qwen3.8)。
