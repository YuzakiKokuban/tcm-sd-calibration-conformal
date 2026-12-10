"""Generate publication-grade Study Design & Three-Tier Triage Flowchart (EN & CN, 300 DPI)."""
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[2]


def draw_box(ax, x, y, w, h, title, body, fc, ec, title_color="#0F2942", title_fs=9.0, body_fs=7.6):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.012,rounding_size=0.02",
        facecolor=fc, edgecolor=ec, linewidth=1.6, zorder=2
    )
    ax.add_patch(box)
    # Header divider subtle band
    ax.text(
        x + w / 2, y + h - 0.016, title,
        ha="center", va="top", fontsize=title_fs, fontweight="bold",
        color=title_color, zorder=3
    )
    ax.text(
        x + w / 2, y + (h - 0.052) / 2, body,
        ha="center", va="center", fontsize=body_fs,
        color="#222222", linespacing=1.32, zorder=3
    )


def draw_arrow(ax, x1, y1, x2, y2, color="#3A506B", rad=0.0):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>", mutation_scale=13,
        linewidth=1.6, color=color,
        connectionstyle=f"arc3,rad={rad}", zorder=4
    )
    ax.add_patch(arr)


def render_flowchart(lang="en"):
    if lang == "cn":
        plt.rcParams.update({
            "font.family": "sans-serif",
            "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        })
        out_path = ROOT / "reports/figures_cn/fig0_study_design_flowchart_cn.png"
    else:
        plt.rcParams.update({
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial"],
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        })
        out_path = ROOT / "reports/figures/fig0_study_design_flowchart.png"

    fig, ax = plt.subplots(figsize=(14.0, 8.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    if lang == "en":
        main_title = "Pre-Registered, Leakage-Controlled Evaluation & Three-Tier Clinical Triage Architecture"
        # Row 1 (y=0.73..0.91)
        draw_box(
            ax, 0.02, 0.73, 0.28, 0.18,
            "1. Source Corpus (TCM-SD)",
            "54,152 de-identified clinical records\n148 normalized syndromes (CC BY-NC-SA)\nFields: chief_complaint + description\n+ detection (99.99% non-empty)",
            "#EDF4FA", "#2B5B84"
        )
        draw_box(
            ax, 0.35, 0.73, 0.30, 0.18,
            "2. Connected-Component Quarantine",
            "Undirected graph over normalized\nuser_id & history keys vs. test index\n2,509 test-connected dev records\npermanently QUARANTINED (0 overlap)",
            "#FDF2EE", "#C05621"
        )
        draw_box(
            ax, 0.70, 0.73, 0.28, 0.18,
            "3. Mutually Exclusive Roles",
            "Train: 34,526 (32,002 groups)\nVal: 5,914 (5,334 groups)\nCal-Temp: 2,852 | Cal-Conf: 2,865\nOfficial Blind Test: 5,486 (5,147 groups)",
            "#EEF7F1", "#2E7D5B"
        )

        # Row 2 (y=0.40..0.64)
        draw_box(
            ax, 0.02, 0.40, 0.45, 0.24,
            "4. Three-Generation Local Single-GPU Training (RTX 5080 16 GB)",
            "• Gen 1 (Linear): Char 1–3g TF-IDF + LinearSVC / SGD Logistic\n"
            "• Gen 2 (Encoder): RoBERTa-wwm-ext (~100M, 512/384 sliding window)\n"
            "• Gen 3 (LLMs): Qwen3.5-0.8B / 2B / 4B / 9B (NF4+LoRA, 3,072 tok)\n"
            "• Zero truncation across all encoders & LLMs (privacy-preserving)\n"
            "• Ablations: F3 (-detection), class weighting, TriCM-DF mixed train",
            "#F5F3FA", "#5B4B8A", body_fs=7.5
        )
        draw_box(
            ax, 0.51, 0.40, 0.21, 0.24,
            "5. Dual Post-Hoc Calibration",
            "Strictly disjoint splits:\n• Temperature T fitted on\n  Cal-Temp (n = 2,852)\n• RAPS (k_reg, λ) tuned\n  only on Cal-Temp\n• Conformal q (α = 0.10)\n  on Cal-Conf (n = 2,865)",
            "#FFF8E7", "#B7791F", body_fs=7.5
        )
        draw_box(
            ax, 0.76, 0.40, 0.22, 0.24,
            "6. SHA-256 Lock Gate",
            "All 10 model bundles\nsealed prior to test fetch\n(pre_unblinding_lock)\n• Single blind pass on\n  official test.json\n• 2,000-rep group Bootstrap\n  + Holm-Bonferroni",
            "#FDECEC", "#B83232", body_fs=7.5
        )

        # Row 3 (y=0.05..0.31)
        draw_box(
            ax, 0.02, 0.05, 0.62, 0.26,
            "7. Three-Tier Selective Clinical Review & TCM Nursing Triage (Qwen3.5-4B/9B, α = 0.10)",
            "• Tier 1 — High-Throughput Screening (THR): Mean 1.30–1.38 syndromes | ~72–76% singleton fast-track\n"
            "• Tier 2 — Balanced Clinical Default (RAPS, rand): Mean 1.79 syndromes | Rare (1–20) cov. 56.6–59.8%\n"
            "• Tier 3 — High-Sensitivity Safety Net (APS, rand): Mean 3.42–3.48 syndromes | Rare cov. 65.6–66.4%\n\n"
            "Singleton (|C(x)| = 1) -> Streamlined workflow   |   Multi-syndrome (|C(x)| > 1) -> Clinician/nurse review",
            "#EAF6F6", "#1D6F72", title_fs=9.0, body_fs=7.6
        )
        draw_box(
            ax, 0.68, 0.05, 0.30, 0.26,
            "8. Robustness & Shift Probes",
            "• Post-Diagnostic Wording Audit:\n  Clean subset (84.52%, n = 4,637)\n  rules out leakage-driven inflation\n\n"
            "• Cross-Specialty Shift (TriCM-DF):\n  3,482 exploratory acupuncture cases\n  Zero-shot drop & 50%-split recalibration",
            "#F2F4F8", "#4A5568", title_fs=9.0, body_fs=7.6
        )
    else:
        main_title = "预注册、严格防泄漏评测与三级中医临床分诊架构总览"
        draw_box(
            ax, 0.02, 0.73, 0.28, 0.18,
            "1. 原始基准语料 (TCM-SD)",
            "54,152 例公开脱敏中文病历\n148 类规范化单参考证候\n字段：主诉 + 病史 + 检诊发现\n（detection 非空率 99.99%）",
            "#EDF4FA", "#2B5B84"
        )
        draw_box(
            ax, 0.35, 0.73, 0.30, 0.18,
            "2. 无向连通图传递去重隔离",
            "基于规范化 user_id 与病史文本键\n对照官方测试索引构建连通分量\n2,509 条与测试集连通的开发记录\n永久置入隔离区（活跃角色零重叠）",
            "#FDF2EE", "#C05621"
        )
        draw_box(
            ax, 0.70, 0.73, 0.28, 0.18,
            "3. 连通组互斥冻结角色",
            "训练集：34,526（32,002 组）\n验证集：5,914（5,334 组）\n温度校准 2,852 | 共形校准 2,865\n官方盲测集：5,486（5,147 组）",
            "#EEF7F1", "#2E7D5B"
        )

        draw_box(
            ax, 0.02, 0.40, 0.45, 0.24,
            "4. 单卡本地三代模型训练（RTX 5080 16GB，病历不出本地）",
            "• 第一代（线性）：字符 1–3g TF-IDF + LinearSVC / SGD Logistic\n"
            "• 第二代（编码器）：RoBERTa-wwm-ext（~100M，512/384 滑窗零截断）\n"
            "• 第三代（大模型）：Qwen3.5-0.8B / 2B / 4B / 9B（NF4+LoRA，3,072）\n"
            "• 全部编码器与大模型实现零截断本地训练（保护临床隐私）\n"
            "• 受控消融：族 F3 去除检诊字段、长尾加权、TriCM-DF 跨专科混训",
            "#F5F3FA", "#5B4B8A", body_fs=7.5
        )
        draw_box(
            ax, 0.51, 0.40, 0.21, 0.24,
            "5. 严格互斥双校准",
            "零泄漏后处理管线：\n• 温度缩放 T 拟合于\n  温度校准集（n=2,852）\n• RAPS 超参仅在\n  温度校准集网格优选\n• 共形分位数 q（α=0.10）\n  计算于共形集（n=2,865）",
            "#FFF8E7", "#B7791F", body_fs=7.5
        )
        draw_box(
            ax, 0.76, 0.40, 0.22, 0.24,
            "6. SHA-256 封盘盲测",
            "下载有答案 test.json 前\n锁定全部 10 个候选模型\n（pre_unblinding_lock）\n• 唯一一次官方盲测\n• 2,000 次连通组 Bootstrap\n  + Holm-Bonferroni 校正",
            "#FDECEC", "#B83232", body_fs=7.5
        )

        draw_box(
            ax, 0.02, 0.05, 0.62, 0.26,
            "7. 三级选择性临床复核与中医辨证施护分诊配置（Qwen3.5-4B/9B，α = 0.10）",
            "• 一级高效初筛（THR）：平均 1.30–1.38 证候 | 约 72–76% 单证候高置信流转\n"
            "• 二级临床均衡默认（随机化 RAPS）：平均 1.79 证候 | 罕见层(1–20) 覆盖 56.6–59.8%\n"
            "• 三级高敏安全网（随机化 APS）：平均 3.42–3.48 证候 | 罕见层(1–20) 覆盖 65.6–66.4%\n\n"
            "单证候 (|C(x)| = 1) → 常规高效流转   |   多证候 (|C(x)| > 1) → 自动触发医师/专科护师复核",
            "#EAF6F6", "#1D6F72", title_fs=9.0, body_fs=7.6
        )
        draw_box(
            ax, 0.68, 0.05, 0.30, 0.26,
            "8. 稳健性与分布偏移探针",
            "• 诊后提示词时间边界审计：\n  净子集（84.52%，n=4,637）\n  排除诊后词泄漏抬分可能\n\n"
            "• 跨专科针灸偏移（TriCM-DF）：\n  3,482 例探索性针灸医案\n  零样本退化与 50% 重校准测试",
            "#F2F4F8", "#4A5568", title_fs=9.0, body_fs=7.6
        )

    # Clean non-overlapping arrows along corridors between rows
    draw_arrow(ax, 0.312, 0.82, 0.338, 0.82)
    draw_arrow(ax, 0.662, 0.82, 0.688, 0.82)
    # Row 1 -> Row 2 corridor (y = 0.685)
    ax.plot([0.84, 0.84, 0.245], [0.718, 0.685, 0.685], color="#3A506B", lw=1.6, zorder=4)
    draw_arrow(ax, 0.245, 0.685, 0.245, 0.652)
    # Row 2 horizontal
    draw_arrow(ax, 0.482, 0.52, 0.498, 0.52)
    draw_arrow(ax, 0.732, 0.52, 0.748, 0.52)
    # Row 2 -> Row 3 corridor (y = 0.355)
    ax.plot([0.87, 0.87], [0.388, 0.355], color="#3A506B", lw=1.6, zorder=4)
    ax.plot([0.33, 0.87], [0.355, 0.355], color="#3A506B", lw=1.6, zorder=4)
    draw_arrow(ax, 0.33, 0.355, 0.33, 0.322)
    draw_arrow(ax, 0.83, 0.355, 0.83, 0.322)

    ax.text(0.5, 0.96, main_title, ha="center", va="center", fontsize=12.5, fontweight="bold", color="#0F2942")
    fig.savefig(out_path)
    plt.close(fig)
    print("SAVED:", out_path)


if __name__ == "__main__":
    render_flowchart("en")
    render_flowchart("cn")
