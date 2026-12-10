# FlashAttention 兼容性与性能结论

2026-12-05。范围：判断本机 Qwen3.5-4B 分类器何时可用 FlashAttention，验证 Windows 上可落地的方案，并测量真实收益。正式训练环境与 checkpoint 全程未被修改。

## 一、结论摘要

1. FlashAttention 2 在本机 **可以运行且数值正确**，但对**当前训练配置（micro-batch 1、序列 ≈222）没有加速，反而更慢**。
2. 用户在 2026-12-05 选择的 **Torch 2.10 + Hugging Face kernels 路线存在上游缺陷**：`kernels` 库只查询 kernel 类型仓库，而该仓库没有 Windows 变体。
3. 已找到绕过办法并用 HF 官方 Windows 构建验证成功，但该构建只能从**即将下线的 model 类型仓库**取得。
4. 因此 FlashAttention **不应作为本轮续训的加速手段**；主要加速应来自 FLA（24 个 linear-attention 层）与批处理。

## 二、FlashAttention 2 的启用条件

全部满足才可用：

1. GPU 架构编译进二进制（本机需 sm120）。HF 的 `build.toml` 声明 `cuda-capabilities = [8.0, 9.0, 10.0, 12.0]`，包含 12.0。
2. 数据类型 BF16/FP16；当前训练使用 BF16。
3. `head_dim <= 256`；Qwen3.5 正好 256，且 dropout=0，消费级显卡可做 256 维反向。
4. 支持 GQA；当前 full-attention 层为 16 个 Q heads、4 个 KV heads。
5. Python ABI、Torch 大版本、CUDA 大版本、C++ ABI 必须与二进制完全一致，否则加载失败或崩溃。
6. 必须以 `attn_implementation="flash_attention_2"` 加载；仅安装包不代表启用。
7. 右侧 padding 会走 Transformers 的 unpad/varlen 路径，额外开销需要实测。

## 三、Torch 2.10 + HF kernels 路线：上游阻塞（已复现）

环境：Python 3.11.16、`torch 2.10.0+cu128`（官方 SHA-256 `3523fda6e2cfab2b04ae09b1424681358e508bb3faa11ceb67004113d5e7acad`）、`kernels 0.16.2`、`transformers 5.17.0`，未安装 `flash_attn` 包。

关键事实：

- Transformers 5.17.0 要求 `0.16.0 <= kernels < 0.17.0`，因此 kernels 0.19.1 会被判定不可用。
- `kernels` 的 `get_variants()` 使用 `repo_type="kernel"`。该仓库 **24 个变体全部是 linux/xpu，没有 Windows**。
- Windows 变体（`torch210-cu128-x86_64-windows`、`torch210-cu130-x86_64-windows`）只存在于 **model 类型仓库**（44 个变体），而该仓库按官方说明将于 2026-09-13 起移除。
- 实际报错为 `FileNotFoundError: Cannot find a build variant for this system`，候选列表仅含 linux。

因此 **直接 `pip install kernels` + 指定 `flash_attention_2` 在 Windows 上不可用**，不是版本选择或配置问题。

## 四、绕过办法（已验证可用）

把 HF 官方 Windows 构建重新打包为普通 `flash_attn` 包，让 Transformers 走其成熟的 FA2 导入路径。

脚本：`experiments/kernel-probe/install_hf_windows_shim.py`（用硬链接，不复制 965 MB 二进制）。

验证结果（`torch 2.10.0+cu128`、RTX 5080、sm120）：

- `is_flash_attn_2_available()` → `True`，`flash_attn_func` / `flash_attn_varlen_func` / `pad_input` 均可导入。
- 原始算子 `[B=2,T=512]`、BF16、16/4 GQA、causal、反向：输出误差最大 `0.0078125`，梯度误差 `1.5e-8 ~ 6e-8`，全部有限，稳态约 1.5–2.9 ms。
- Qwen3.5 实测（16 heads / 4 KV / head_dim 256）：
  - 无 padding：输出最大误差 `0.00195`，输入梯度误差 `7.45e-9`
  - 右侧 padding（varlen 路径）：输出最大误差 `0.00195`，输入梯度误差 `2.14e-7`

结论：HF 的 Windows 二进制本身是正确的，问题只在分发层。

## 五、性能实测：FA2 只在较 batch×seq 才净赢

CUDA events、20 次迭代取中位数，单层 Qwen3.5 full-attention（含投影、norm、RoPE、反向）：

| 形状 | 无 padding | 右侧 padding |
| --- | --- | --- |
| B=2, T=192 | FA2 `0.56×`（更慢） | FA2 `0.78×`（更慢） |
| B=4, T=512 | FA2 `1.40×` | FA2 `1.28×` |

- B=2/T=192 时：FA2 17.3 ms vs SDPA 9.7 ms（无 padding）；12.2 vs 9.5 ms（padding）。
- B=4/T=512 时：FA2 11.5 ms vs SDPA 16.0 ms（无 padding）；12.9 vs 16.5 ms（padding）。

原因：注意力开销随 `batch × seq²` 增长，而投影等线性层随 `batch × seq` 增长。T≈200 时注意力占比很小，FA2 的调度与 varlen unpad/repad 开销反而占主导。交叉点在 `batch×seq ≈ 2048` 附近。

**重要**：Qwen3.5 只有 8/32 层是 full-attention，其余 24 层是 linear-attention（由 FLA 而非 FlashAttention 加速）。即便这 8 层提速 1.3×，整模型收益也远小于该数字。

早期"单算子快数百倍"的观察来自与 **math 后端**在 `T=512` 下的对比，不代表真实层或整模型收益。另外本机 GPU 与其他程序共享，绝对耗时波动较大，上表为同进程对照，仅用于判断方向。

## 六、建议

1. **不要为当前 micro-batch=1 的续训启用 FlashAttention**，它会拖慢或基本持平。
2. 若先完成批处理优化（micro-batch 4、序列 512），FA2 才转为正收益（约 1.3× 于那 8 层）。
3. 主要加速来源仍是：**FLA（24 个 linear 层，已单算子验证）** + micro-batch/动态 padding + 批量验证。
4. 若确实要长期使用 FlashAttention，最稳妥是 **WSL/Linux**（官方 Linux wheel 覆盖 Torch 2.4–2.10）或接受 HF model 仓库下线的风险快照。
5. 在空闲 GPU 上用真实训练循环复测，才能给出整模型数字；本次所有测量均在共享 GPU 上进行。

## 七、产物与状态

- 隔离环境：`.venv-fa-probe`（3.28 GiB，Torch 2.11+cu130 + 社区 wheel）、`.venv-kernels-probe`（5.56 GiB，Torch 2.10+cu128 + kernels + shim）。
- 缓存：`.cache/kernel-probe`、`.cache/kernels-probe`（合计 5.53 GiB，含已校验 wheel 与 Windows 变体）。
- 脚本：`probe_fa2.py`、`probe_hf_windows_fa2.py`、`probe_qwen_fa2.py`、`bench_qwen_fa2.py`、`bench_qwen_fa2_events.py`、`install_hf_windows_shim.py`，均在 `experiments/kernel-probe/`。
- 正式 `.venv-train27` 未变：`torch 2.11.0+cu128`，无 `flash_attn` / `kernels` / `fla`。
- 正式 checkpoint 仍为 `step-00007158-40fbbbb3`，6 个 SHA-256 全部一致。
- 正式训练未恢复。

## 参考

- FlashAttention 仓库与要求：https://github.com/Dao-AILab/flash-attention
- HF FA2 kernel 仓库（kernel/model 两种视图）：https://huggingface.co/kernels-community/flash-attn2
- kernels 库：https://github.com/huggingface/kernels
- Qwen3.5 环境建议：https://swift.readthedocs.io/en/v4.6/BestPractices/Qwen3_8-Best-Practice.html
