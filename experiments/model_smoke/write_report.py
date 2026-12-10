"""Write an inspectable report from the latest completed 2B and 4B runs."""
import json
from pathlib import Path
import statistics

root = Path(__file__).resolve().parents[2]
models = ["Qwen3.5-2B", "Qwen3.5-4B"]
selected = []
for model in models:
    completed = sorted((root / "runs").glob(f"smoke-{model}-*/summary.json"))
    if not completed:
        raise RuntimeError(f"No completed run: {model}")
    directory = completed[-1].parent
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in (directory / "outputs.jsonl").read_text(encoding="utf-8").splitlines()]
    if len(rows) != 5 or len({row["case_id"] for row in rows}) != 5:
        raise RuntimeError("Incomplete or duplicate case outputs")
    selected.append((directory, summary, rows))

lines = ["# Windows 原生小模型推理试跑", "", "日期：2026-11-30（Asia/Shanghai）。",
    "", "这是五条合成病例的探索测试，没有专家金标准，不代表临床辨证准确率。当前未开展训练，也未完成原搭建计划的 Phase 0–2。",
    "", "当前纳入 Qwen3.5-2B、4B；2B 以下模型被用户排除，早期文件保留但不纳入此报告。Qwen3.8-27B 未下载或训练。",
    "", "## 实际环境与设置", "",
    "Windows 原生 Python 3.11.16；PyTorch 2.11.0+cu128；Transformers 5.24.1；RTX 5080 16GB；主机约 32GB RAM。CUDA 张量运算已执行成功。",
    "", "同一五条合成病例、同一提示词、seed=42、BF16、单条串行、非思考模式、greedy 解码，输出上限 384 tokens。Qwen3.5 完整模型加载，输入只有文本。",
    "", "`causal_conv1d` 和 `flash-linear-attention` 未安装，使用 PyTorch 回退实现。未预热且未控制其他应用负载，耗时不能作为受控性能基准。显存列为 PyTorch 分配峰值，不是整个 GPU 占用，也不是训练显存。",
    "", "## 实测汇总", "",
    "| 模型 | 病例数 | 严格 JSON 格式通过 | 截断数 | 单条耗时中位数 | PyTorch 分配峰值 |",
    "|---|---:|---:|---:|---:|---:|"]
for directory, summary, rows in selected:
    lines.append(f"| {summary['model_id']} | {len(rows)} | {sum(r['format_valid'] for r in rows)}/5 | {sum(r['hit_token_limit'] for r in rows)} | {statistics.median(r['latency_seconds'] for r in rows):.2f} 秒 | {summary['max_peak_torch_allocated_mib']/1024:.2f} GiB |")
lines += ["", "格式检查直接解析原始输出；Markdown 代码围栏会判为不通过，不自动剥离或修补回答。格式结果不评判医学正确性。",
    "", "## 原始输出与来源", ""]
for directory, summary, rows in selected:
    cases = {c["case_id"]: c for c in json.loads((directory / "cases.json").read_text(encoding="utf-8"))}
    lines += [f"### {summary['model_id']}", "", f"官方提交：`{summary['revision']}`。", "", f"运行目录：`{directory}`。", ""]
    for row in rows:
        lines += [f"#### {row['case_id']}", "", "合成输入：" + cases[row["case_id"]]["text"], "",
            f"耗时 {row['latency_seconds']:.2f} 秒；输出 {row['generated_tokens']} tokens；严格 JSON 通过：{row['format_valid']}；达到输出上限而未终止：{row['hit_token_limit']}。", "",
            "````text", row["raw_output"], "````", ""]
lines += ["## 微调规模建议（容量评估，尚未本机训练验证）", "",
    "本项目建议先验证 Qwen3.5-4B BF16 LoRA。Unsloth 专用指南给出的参考显存约为 4B 10GB、9B 22GB，并因量化差异不推荐 Qwen3.5 的 4-bit QLoRA。参考值不代表本机当前 Windows 实现的保证。",
    "", "跨其他合适架构，约 14B 的 4-bit QLoRA 可作为短序列、小 batch 和梯度检查点下的容量实验目标；没有完成本机前向、反向、优化器更新前，不声称可稳定训练。Qwen3.8 最小官方开放规格为 27B，不作为当前 16GB 显卡的常规微调目标。",
    "", "来源：[Qwen3.5 微调指南](https://unsloth.ai/docs/models/qwen3.5/fine-tune)、[通用最低配置参考](https://unsloth.ai/docs/get-started/fine-tuning-for-beginners/unsloth-requirements)、[Qwen3.8 官方仓库](https://github.com/QwenLM/Qwen3.8)。", ""]
out = root / "reports/model_smoke_windows.md"
out.parent.mkdir(exist_ok=True)
out.write_text("\n".join(lines), encoding="utf-8")
print(out)
