# Phase 0 本地环境

2026-12-01 初次侦察。运行归档另含实际实验解释器和依赖版本。

| 项目 | 本机观测 |
| --- | --- |
| 系统 | Windows 11 专业工作站版 Insider Preview，10.0.29712 |
| CPU | Intel Core Ultra 7 270K Plus，24 核 / 24 逻辑处理器 |
| RAM | OS 可见 32792460 KiB，侦察时可用 11366032 KiB |
| 磁盘 | F: 可用 523.07 GiB，C: 可用 94.35 GiB |
| GPU | NVIDIA GeForce RTX 5080，16303 MiB，WDDM |
| 驱动 | 621.40，nvidia-smi 报告 CUDA UMD 13.5 |
| CUDA Toolkit | nvcc 未在 PATH |
| Python | 系统 3.14.7，此外检测到 3.11、3.12、3.13 |
| 既有 PyTorch | 系统 2.14.0，两个原项目环境均为 2.11.0+cu128 / Python 3.11.16 |
| scikit-learn | 系统与两个原项目环境未安装，另建 CPU 环境用于基线 |

| 本地模型目录 | 当前顶层 safetensors 总量（GiB） |
| --- | ---: |
| Qwen3-0.6B | 1.40 |
| Qwen3.5-0.8B | 1.63 |
| Qwen3.5-2B | 4.24 |
| Qwen3.5-4B | 8.68 |
| Qwen3.8-27B | 20.24 |
| Qwen3.8-27B-unsloth-bnb-4bit | 20.81 |

上述大小来自现有文件，两个 27B 目录的快照完整性与显存可行性待核验。Phase 0–4 使用 CPU，不加载模型权重，也不连接远程计算资源。
