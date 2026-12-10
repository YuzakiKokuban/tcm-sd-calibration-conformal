# 本地小模型探索试跑

本目录是独立的推理试验，尚未完成原计划的 Phase 0–2 工程底座。不训练、不接入真实病例。合成案例没有专家金标准，不能用于报告中医辨证准确率。

小模型推理对比范围为 **Qwen3.5-2B、Qwen3.5-4B**。用户明确不再测试 2B 以下模型，早期 Qwen3-0.6B 运行记录和 0.8B 下载文件仅保留为历史，不纳入当前对比。后续用户已授权下载 Qwen3.8-27B 并验证最小卸载微调，当前工作入口见 `../train27/README.md`。

## 后续微调规模判断（2026-11-30，未实测训练）

本机 RTX 5080 16GB、32GB RAM，选择 Windows 原生环境。当前只有推理验证，不能将加载或生成成功等同于可完成反向传播和优化器更新。

- 正式训练起点建议 Qwen3.5-4B BF16 LoRA。Unsloth 的模型专用指南给出约 10GB 的参考显存；该数值不是本机 Windows 当前实现的实测值。
- Qwen3.5-9B BF16 LoRA 的同源参考约 22GB，超过本机显存；该指南也因量化差异而不推荐 Qwen3.5 系列 4-bit QLoRA。
- 若换用其他合适架构，约 14B 的 4-bit QLoRA 可列为容量实验目标，但不是已确认的本机上限。需按具体模型、序列长度、batch size、LoRA rank、梯度检查点和优化器做单步训练验证。
- 官方 Qwen3.8 当前最小开放规格为 27B。其普通 BF16 LoRA 或常规 QLoRA 不作为本机主线，不下载权重。

参考：https://unsloth.ai/docs/models/qwen3.5/fine-tune 、https://unsloth.ai/docs/get-started/fine-tuning-for-beginners/unsloth-requirements 、https://github.com/QwenLM/Qwen3.8 。这些判断针对纯文本 SFT 的容量讨论，不是全参训练或 GRPO 的资源承诺。

## 当前采用 Windows 原生环境

用户已选择 Windows 原生运行，以下 PowerShell 命令为当前入口：

```powershell
cd F:\TCM-SD
python experiments/model_smoke/bootstrap_windows.py
python experiments/model_smoke/download_models.py --model Qwen3.5-2B
.\.venv-smoke\Scripts\python.exe -X utf8 experiments/model_smoke/run.py --model Qwen/Qwen3.5-2B --local-model models/Qwen3.5-2B
```

另一个模型把命令中的模型名换为 `Qwen3.5-4B`。下载脚本使用系统 Python 3.14 的标准库；推理使用项目 `.venv-smoke` 内的 Python 3.11，不需要激活虚拟环境。

一般依赖从阿里云 PyPI 镜像获取，PyTorch CUDA wheel 从交大镜像获取并与官方索引提供的 SHA256 对照校验。模型先获取 Hugging Face 官方仓库提交和文件哈希，小文件通过 HF-Mirror 获取，LFS 大文件通过 Qwen 的 ModelScope 仓库获取，逐文件核验官方 LFS SHA256 或 Git blob SHA1。ModelScope 的 `master` 仅用于取文件，只有与锁定的 Hugging Face 提交内容相符时才接受。镜像不用于托管推理。模型保存在 `models/`，下载缓存保存在 `.cache/`，均被 Git 忽略。

`requirements.windows.lock.txt` 记录安装版本；`download_sources.windows.json` 记录 PyTorch 下载地址与校验值。Windows 环境使用 PyTorch 官方 CUDA wheel 自带的运行库，不修改系统 CUDA 或驱动。当前脚本是探索试验，尚未实现训练；后续训练需另建数据划分、训练配置和验证流程。

下方 WSL 说明仅保留为早期尝试记录，当前不继续推进该环境。

## 运行位置

- 源码：`F:\TCM-SD`，WSL 中为 `/mnt/f/TCM-SD`。
- 隔离 Python、uv：`~/.local/share/tcm-sd-smoke/`。
- 模型缓存：Hugging Face 默认的 WSL 用户缓存；不放入 Git。
- 输出：`runs/smoke-<model>-<UTC timestamp>/`，每次独立生成。

## 准备环境

在 WSL Ubuntu 中运行：

```bash
cd /mnt/f/TCM-SD
python3 experiments/model_smoke/bootstrap.py
```

引导脚本下载 PyPI 发布的 uv 并核对 PyPI 文件 SHA256，建立独立 Python 3.11 环境，使用 PyTorch 官方 cu128 索引和 PyPI 稳定版依赖。不会修改驱动、系统 CUDA、系统 Python 或 shell 配置。首次运行后写入 `requirements.lock.txt`（已安装版本快照，非跨平台锁）。

已存在环境时，直接运行下方推理命令，不必重复执行引导脚本。

## WSL 运行命令（当前不采用）

```bash
~/.local/share/tcm-sd-smoke/venv/bin/python experiments/model_smoke/run.py --model Qwen/Qwen3.5-2B
~/.local/share/tcm-sd-smoke/venv/bin/python experiments/model_smoke/run.py --model Qwen/Qwen3.5-4B
```

脚本先解析仓库 revision 为不可变提交哈希，再下载权重和配置；使用内置 Transformers 类，`trust_remote_code=False`。Qwen3.5 仅输入文字，但加载完整官方模型，不对视觉能力进行验证。

每个模型使用相同五条合成病例、同一提示词、BF16、非思考模式和 greedy 解码（用于固定本次观察条件，不是厂商建议采样方案），最多输出 384 tokens。保存原始回答、JSON 格式检查、实际模型提交、输入哈希、依赖版本、单条耗时与 PyTorch 分配/保留显存。JSON 检查不验证医学正确性；不会自动清理 Markdown、修补回答或掩盖截断。

输入包含：三条典型症状、一条信息不足案例、一条矛盾记录案例。观察模型是否引用输入证据、识别缺失信息、避免补造体征，以及是否遵守 JSON 格式。

耗时包含首次执行开销，未进行预热、多次采样或独占 GPU 控制；PyTorch 显存统计不包含其他应用、驱动和所有非 PyTorch 分配。Qwen3.5 若缺少可选融合内核会使用较慢的回退实现。不得将这些记录解释为受控性能基准。

## 官方资料

- https://huggingface.co/Qwen/Qwen3.5-2B
- https://huggingface.co/Qwen/Qwen3.5-4B
- https://huggingface.co/docs/transformers/model_doc/qwen3_5
- https://pytorch.org/get-started/locally/
