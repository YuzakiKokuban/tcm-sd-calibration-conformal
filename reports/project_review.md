# Phase 0 项目审查

2026-12-01，工作目录 F:\TCM-SD。

- `git status --short --branch` 与 `git log -n 5 --oneline` 均返回当前目录和上级目录没有 Git 仓库。保留既有目录与历史运行，新增运行用源码哈希记录版本。
- 根目录中有 `TCM-SD-Lab-PLAN-LOCAL.md`，没有根 README、src 包或项目级测试。以本次 Phase 0–4 指令为准。
- `experiments/model_smoke/` 提供本地生成式试跑、环境捕获和快照归档的参考。现有报告中的 2B/4B 是五例合成输入上的格式与资源观测，不能当作分类基准。新流水线沿用按 run 归档的做法。旧脚本与旧产物保持原样。
- `experiments/train27/` 包含环境探针与依赖锁。模型目录有同名文件及 safetensors，旧报告仅反映其撰写时的状态。当前仅盘点文件大小，完整性、可加载性与训练可行性未核验。
- 数据文件名、常见数据后缀、项目根、已有 runs 与缓存目录盘点中，未定位获准的 TCM-SD、ZY-BERT 或 TCMEval-SDT 研究数据。已知 `experiments/model_smoke/cases.jsonl` 属于旧合成试跑。真实数据分支因授权与来源无法确认而暂停，Phase 1 使用独立的合成版本。
- 需要新增数据审计、四段划分、传统分类、分离校准及结果评测。旧生成式脚本缺少这一任务的监督标签、划分和概率契约，保留为独立探索资产。
