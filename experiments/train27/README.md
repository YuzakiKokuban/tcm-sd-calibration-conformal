# Qwen3.8-27B 本机微调可行性测试

最新状态（2026-12-01）：两份模型均已下载并核验；NF4 运行时检查通过；两次 27B 加载因当前空闲系统内存不足被拒绝，未进入训练。详见 `../../reports/qwen38_27b_feasibility.md`。下一步等待用户释放约 4–6GiB 系统内存。

用户已于 2026-11-30 授权下载 Qwen3.8-27B，并测试本机是否能够进行微调。此授权更新了原始搭建计划中暂不下载 27B、不启动 LoRA 的旧阶段范围。本实验只用合成文本，最多两步，不是正式训练。

## 环境与来源

- Windows 原生，RTX 5080 16GB、主机 RAM 32GB。
- 独立环境：`F:\TCM-SD\.venv-train27`，不改动 `.venv-smoke`。
- 原始权重：`Qwen/Qwen3.8-27B`，保存到 `models/Qwen3.8-27B`。
- 训练用 NF4 权重：`unsloth/Qwen3.8-27B-unsloth-bnb-4bit`，保存到同名 `models/` 子目录。它是第三方训练用量化版本，不是 Qwen 官方 BF16 权重，也不是 GGUF。
- 下载时保存官方 Hugging Face 仓库的 metadata、提交哈希、LFS SHA256 / Git blob SHA1；从已获用户允许的 ModelScope/HF-Mirror 获取内容，并逐文件核验。恢复下载保持已记录的提交。
- Unsloth 指南标注常规 27B QLoRA 需要 24GB 显存。本机 16GB 需要额外验证训练时的 CPU 层卸载，不承诺一定成功。

## 本轮检查

```powershell
cd F:\TCM-SD
python -u experiments/model_smoke/download_models.py --model Qwen3.8-27B
python -u experiments/model_smoke/download_models.py --model Qwen3.8-27B-unsloth-bnb-4bit
.\.venv-train27\Scripts\python.exe -u -X utf8 experiments/train27/check_runtime.py
.\.venv-train27\Scripts\python.exe -u -X utf8 experiments/train27/probe.py
```

`check_runtime.py` 检查 Unsloth 导入、NF4 CUDA 运算和输入梯度；它不加载大模型，不证明 27B 可训。

`probe.py` 仅接受已完成并带来源清单的 27B NF4 本地快照。使用 Unsloth `offload_layers="auto"`、batch 1、最大序列长度 128、rank 4、仅 q/v LoRA、梯度检查点。两条明确标记的合成输入只用于验证机械流程。

通过条件为：前向 loss 有限、反向梯度非零且有限、优化器实际改变适配器参数、适配器文件可保存。默认最多两步、900 秒；系统可用内存连续三次低于 768MiB 时中止。每阶段写入独立的 `runs/train27-probe-*/status.json`，失败保留 `error.txt`，成功记录参数更新、耗时、显存、系统内存及适配器哈希。

即使通过，也只能说明这套极短文本、低 rank 的最小设置可完成更新，不代表长序列、全线性层 LoRA、正式数据、长期运行或医疗效果已验证。

## 依赖

`../model_smoke/train27.in` 是本轮依赖约束，`requirements.windows.lock.txt` 记录实际版本。PyTorch 2.11.0+cu128 复用此前已校验的安装包。训练环境采用 Unsloth 要求的 Transformers 5.17.0；既有推理环境仍保留 5.24.1。国内镜像未同步的 Unsloth wheel 由 `fetch_train27_wheels.py` 从官方 PyPI 按发布哈希获取，其余依赖使用国内镜像。

## 参考

- https://unsloth.ai/docs/models/qwen3.8/train
- https://github.com/unslothai/unsloth/pull/12705
- https://github.com/unslothai/unsloth/pull/12996
- https://huggingface.co/Qwen/Qwen3.8-27B
- https://huggingface.co/unsloth/Qwen3.8-27B-unsloth-bnb-4bit
