# Qwen3.8-27B 下载与微调可行性记录

更新：2026-12-01，Asia/Shanghai。

**下载完成；两次最小 QLoRA 测试均在模型加载时被系统内存保护拒绝，尚未完成训练步骤。**

## 已完成的下载

| 项目 | Qwen 官方原始权重 | Unsloth 训练用 NF4 权重 |
|---|---|---|
| 仓库 | `Qwen/Qwen3.8-27B` | `unsloth/Qwen3.8-27B-unsloth-bnb-4bit` |
| 提交 | `37561816e66b5b9153b1b64c10968c18c1e6f4a0` | `8aa5f05d26b7205477066e1449e0af13f762a299` |
| 权重文件 | 18/18 个 safetensors 分片 | 1 个 safetensors 文件 |
| 权重大小 | 55,563,006,776 字节，55.56GB / 51.75GiB | 22,344,833,801 字节，22.34GB / 20.81GiB |
| 本地目录 | `F:\TCM-SD\models\Qwen3.8-27B` | `F:\TCM-SD\models\Qwen3.8-27B-unsloth-bnb-4bit` |

两份快照均保存 `official_metadata.json` 和 `snapshot_manifest.json`。大文件按各自发布仓库的 LFS SHA256 核验，小文件按 Git blob SHA1 核验。下载来自用户允许的 ModelScope/HF-Mirror，哈希来自对应 Hugging Face 发布仓库。

量化版本与 Unsloth 发布物一致，不表示它与 Qwen BF16 权重逐字节相同。部分模块保留高精度，因此量化权重实际约 22.34GB，不能直接按 27B × 0.5 字节估算。它是训练用 NF4，不是 GGUF。

## 已验证的运行时

独立 Windows 环境 `.venv-train27`：Python 3.11.16、PyTorch 2.11.0+cu128、Transformers 5.17.0、Unsloth / Zoo 2026.11.13、bitsandbytes 0.50.2、triton-windows 3.6.0.post26。完整版本见 `experiments/train27/requirements.windows.lock.txt`。

硬件：RTX 5080 16303MiB，系统 RAM 约 31.27GiB（标称 32GB）。既有 `.venv-smoke` 保留，未修改系统驱动、CUDA 或 Python。

`check_runtime.py` 已退出成功：Unsloth 可导入，NF4 CUDA Linear4bit 完成前向与输入梯度反向，梯度有限且非零。这个小算子检查不代表 27B 可训练。

## 两次实际加载测试

共同目标：本地 NF4 快照、合成纯文本、batch 1、最大序列长度 128、rank 4、仅 q/v LoRA、梯度检查点、最多两步。没有下载正式训练数据集，没有运行全量微调。

| 运行目录（位于 `runs/`） | 请求显存预算 | 训练预留 | 规划卸载层 | 结果 |
|---|---:|---:|---:|---|
| `train27-probe-20261130T164456.948182Z` | 14.0GiB | 2.0GiB | 38/64 | 加载被 RAM 保护拒绝 |
| `train27-probe-20261130T164743.110969Z` | 15.5GiB | 0.75GiB | 37/64 | 加载被 RAM 保护拒绝 |

第一次：框架报告卸载层需要约 8.8GiB，在保留约 4.7GiB 系统余量后只有约 4.9GiB 可用，最多容纳约 22 层。

第二次：框架报告需要约 8.6GiB，同口径只有约 5.1GiB 可用，最多容纳约 23 层。规划另有约 2.37GiB 的输入嵌入表卸载，其实际加载安排也需验证。

两次开始加载时系统可用 RAM 分别约 10.48GiB、10.43GiB。均未进入前向 loss、反向传播或优化器更新，没有 LoRA checkpoint。运行目录保留配置、环境、状态、模型来源清单和 `error.txt`。训练显存峰值与每步耗时目前未知。

## 下一步条件

建议先关闭不需要的软件，将系统可用 RAM 提高到约 16GiB，即额外释放约 4–6GiB，再重试。这个目标依据本次内存缺口和加载余量估算，不保证释放后必然成功。

```powershell
cd F:\TCM-SD
.\.venv-train27\Scripts\python.exe -u -X utf8 experiments/train27/probe.py --gpu-budget-gib 15.5 --reserve-gib 0.75
```

通过条件仍为：实际启用 CPU 层卸载、loss 有限、梯度非零且有限、优化器改变适配器参数、适配器可保存。脚本保留默认 900 秒、最多两步和低内存中止条件，不关闭框架的系统内存保护。

本结论仅限当前 Windows 软件栈与后台内存占用，不能据此断言所有 16GB 显存 + 32GB RAM 配置都不能微调 27B。当前安装版本的 Unsloth 磁盘分层要求 Linux，未在 Windows 强行启用，也未切换回 WSL。

参考：[Qwen3.8 微调指南](https://unsloth.ai/docs/models/qwen3.8/train)、[层卸载接口](https://github.com/unslothai/unsloth/pull/12705)。
