"""Generate Chinese-labeled 300-DPI mirror versions of all 6 publication figures in reports/figures_cn/."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
AGG_DIR = ROOT / "reports/frozen_aggregates"
FIG_DIR = ROOT / "reports/figures_cn"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "font.size": 9.5,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

COLORS = {
    "linear": "#5B7C99",
    "encoder": "#D9822B",
    "llm": "#2E7D6B",
    "llm_best": "#1B4F43",
    "accent": "#C0392B",
    "muted": "#8C96A0",
}

MODEL_ORDER = [
    ("tfidf_linearsvc", "TF-IDF\nLinearSVC", "linear"),
    ("tfidf_sgd_logistic", "TF-IDF\nSGD LR", "linear"),
    ("roberta_100m_chunked", "RoBERTa\n100M*", "encoder"),
    ("qwen35_08b", "Qwen3.5\n0.8B", "llm"),
    ("qwen35_2b", "Qwen3.5\n2B", "llm"),
    ("qwen35_4b", "Qwen3.5\n4B", "llm_best"),
    ("qwen35_9b", "Qwen3.5\n9B", "llm"),
]


def load_jsons():
    test_data = json.loads((AGG_DIR / "official_test_results.json").read_text(encoding="utf-8"))
    tricm_data = json.loads((AGG_DIR / "stage3_tricm_shift_probe.json").read_text(encoding="utf-8"))
    return test_data, tricm_data


def make_fig1(test_data):
    models = test_data["models"]
    labels = [lbl for _, lbl, _ in MODEL_ORDER]
    colors = [COLORS[c] for _, _, c in MODEL_ORDER]
    x = np.arange(len(MODEL_ORDER))

    acc = [models[k]["accuracy"] * 100 for k, _, _ in MODEL_ORDER]
    mf1 = [models[k]["macro_f1"] * 100 for k, _, _ in MODEL_ORDER]
    nll = [models[k]["calibrated_nll"] for k, _, _ in MODEL_ORDER]
    ece = [models[k]["calibrated_ece"] for k, _, _ in MODEL_ORDER]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    w = 0.38
    axes[0].bar(x - w / 2, acc, w, label="准确率 Accuracy (%)", color=colors, alpha=0.92, edgecolor="white")
    axes[0].bar(x + w / 2, mf1, w, label="148类 Macro-F1 (%)", color=colors, alpha=0.45, hatch="//", edgecolor="#222222", linewidth=0.6)
    axes[0].set_ylim(40, 92)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=8)
    axes[0].set_ylabel("得分 (%)")
    axes[0].set_title("A. 判别能力对比（官方盲测 n=5,486）")
    axes[0].legend(frameon=False, fontsize=8.5, loc="upper right")
    for i, v in enumerate(mf1):
        axes[0].text(x[i] + w / 2, v + 0.9, f"{v:.1f}", ha="center", va="bottom", fontsize=7.3, fontweight="bold")

    axes[1].bar(x, nll, 0.58, color=colors, alpha=0.9, edgecolor="white")
    axes[1].set_ylim(0.55, 0.86)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=8)
    axes[1].set_ylabel("校准后 NLL（越低越好）")
    axes[1].set_title("B. 概率恰当评分（校准后 NLL）")
    for i, v in enumerate(nll):
        axes[1].text(x[i], v + 0.006, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)

    axes[2].bar(x, ece, 0.58, color=colors, alpha=0.9, edgecolor="white")
    axes[2].set_ylim(0, 0.056)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels, fontsize=8)
    axes[2].set_ylabel("校准后 ECE（越低越好）")
    axes[2].set_title("C. 期望校准误差（ECE，10 桶）")
    for i, v in enumerate(ece):
        axes[2].text(x[i], v + 0.0012, f"{v:.4f}", ha="center", va="bottom", fontsize=7.3)

    fig.suptitle("图1：三代模型范式对比——词面判别 vs. 长尾 Macro-F1 与概率校准（*RoBERTa 采用零截断滑窗池化）", fontsize=12, fontweight="bold", y=1.03)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig1_paradigm_and_calibration_cn.png")
    plt.close(fig)


def make_fig2(test_data):
    models = test_data["models"]
    f3 = test_data["preregistered_families"]["F3_input_completeness"]
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.3))

    scales = [0.8, 2.0, 4.0, 9.0]
    keys = ["qwen35_08b", "qwen35_2b", "qwen35_4b", "qwen35_9b"]
    acc = [models[k]["accuracy"] * 100 for k in keys]
    mf1 = [models[k]["macro_f1"] * 100 for k in keys]
    nll = [models[k]["calibrated_nll"] for k in keys]

    ax1 = axes[0]
    ax2 = ax1.twinx()
    ax2.spines["top"].set_visible(False)
    l1 = ax1.plot(scales, mf1, "o-", color=COLORS["llm_best"], linewidth=2.2, markersize=7, label="Macro-F1 (%)")
    l2 = ax1.plot(scales, acc, "s--", color=COLORS["linear"], linewidth=1.8, markersize=6, label="准确率 Accuracy (%)")
    l3 = ax2.plot(scales, nll, "^:", color=COLORS["accent"], linewidth=2.0, markersize=7, label="校准后 NLL（右轴）")
    ax1.set_xscale("log")
    ax1.set_xticks(scales)
    ax1.set_xticklabels(["0.8B", "2B", "4B\n(最优拐点)", "9B"])
    ax1.set_xlabel("同源 Qwen3.5 参数规模（对数刻度）")
    ax1.set_ylabel("准确率 / Macro-F1 (%)")
    ax2.set_ylabel("校准后 NLL（越低越好）", color=COLORS["accent"])
    ax1.set_ylim(48, 88)
    ax2.set_ylim(0.64, 0.71)
    ax1.set_title("A. 同源四尺度缩放曲线（16GB 单卡预算）")
    for s, v in zip(scales, mf1):
        ax1.annotate(f"{v:.2f}%", (s, v), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8, fontweight="bold", color=COLORS["llm_best"])
    lines = l1 + l2 + l3
    ax1.legend(lines, [l.get_label() for l in lines], frameon=False, fontsize=8, loc="center right")

    ab_labels = ["Qwen3.5-4B\n(含检诊3072 vs 512)", "TF-IDF LinearSVC\n(含检诊 vs 主诉+病史)", "TF-IDF SGD LR\n(含检诊 vs 主诉+病史)"]
    ab_keys = ["4B_det3072_minus_4B_ccdesc512", "LinearSVC_det_minus_ccdesc", "SGD_LR_det_minus_ccdesc"]
    y_pos = np.arange(len(ab_keys))
    d_acc = [f3[k]["accuracy"]["point"] * 100 for k in ab_keys]
    e_acc = [[f3[k]["accuracy"]["point"] * 100 - f3[k]["accuracy"]["lower"] * 100 for k in ab_keys],
             [f3[k]["accuracy"]["upper"] * 100 - f3[k]["accuracy"]["point"] * 100 for k in ab_keys]]
    d_mf1 = [f3[k]["macro_f1"]["point"] * 100 for k in ab_keys]
    e_mf1 = [[f3[k]["macro_f1"]["point"] * 100 - f3[k]["macro_f1"]["lower"] * 100 for k in ab_keys],
             [f3[k]["macro_f1"]["upper"] * 100 - f3[k]["macro_f1"]["point"] * 100 for k in ab_keys]]

    h = 0.34
    axes[1].barh(y_pos - h / 2, d_acc, h, xerr=e_acc, capsize=3, color=COLORS["linear"], label="Δ准确率 (%)", alpha=0.9)
    axes[1].barh(y_pos + h / 2, d_mf1, h, xerr=e_mf1, capsize=3, color=COLORS["llm"], label="ΔMacro-F1 (%)", alpha=0.9)
    axes[1].axvline(0, color="#333333", linestyle="--", linewidth=0.8)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(ab_labels, fontsize=8.5)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("纳入临床检诊字段 detection 的增益（%，95% CI）")
    axes[1].set_title("B. 临床输入完整性消融（全部 p_Holm ≤ 0.011）")
    axes[1].legend(frameon=False, fontsize=8.5, loc="lower right")
    for i, k in enumerate(ab_keys):
        axes[1].text(d_mf1[i] + e_mf1[1][i] + 0.15, y_pos[i] + h / 2, f"+{d_mf1[i]:.2f}% (p={f3[k]['macro_f1']['p_holm']:.3f})", va="center", fontsize=7.5)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig2_homologous_scaling_and_input_ablation_cn.png")
    plt.close(fig)


def make_fig3(test_data):
    models = test_data["models"]
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.4))

    labels = [lbl for _, lbl, _ in MODEL_ORDER]
    x = np.arange(len(MODEL_ORDER))
    variants = [
        ("thr", "THR", "#2E7D6B"),
        ("raps_randomized", "RAPS (随机化)", "#1F618D"),
        ("aps_randomized", "APS (随机化)", "#D9822B"),
        ("aps_deterministic", "APS (确定性)", "#C0392B"),
    ]
    w = 0.2
    for idx, (vkey, vlbl, col) in enumerate(variants):
        vals = [models[k]["adaptive_conformal"][vkey]["metrics"]["mean_set_size"] for k, _, _ in MODEL_ORDER]
        axes[0].bar(x + (idx - 1.5) * w, vals, w, label=vlbl, color=col, alpha=0.9)
    axes[0].set_yscale("log")
    axes[0].set_ylim(1.0, 180)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=7.8)
    axes[0].set_ylabel("平均候选证候集合大小（对数刻度）")
    axes[0].set_title("A. 长尾 APS 灾难性集合膨胀 vs. RAPS 压缩修复")
    axes[0].legend(frameon=False, fontsize=8, ncol=2, loc="upper right")

    for mkey, mlbl, marker, col in [("qwen35_4b", "Qwen3.5-4B", "o", COLORS["llm_best"]), ("qwen35_9b", "Qwen3.5-9B", "s", COLORS["encoder"])]:
        ac = models[mkey]["adaptive_conformal"]
        pts = [
            ("THR", ac["thr"]["metrics"]),
            ("RAPS-确定", ac["raps_deterministic"]["metrics"]),
            ("RAPS-随机", ac["raps_randomized"]["metrics"]),
            ("APS-随机", ac["aps_randomized"]["metrics"]),
        ]
        xs = [m["mean_set_size"] for _, m in pts]
        ys = [m["by_train_frequency"]["1-20"]["coverage"] * 100 for _, m in pts]
        axes[1].plot(xs, ys, marker=marker, linestyle="-", linewidth=2, markersize=7, color=col, label=mlbl)
        for name, m in pts:
            if mkey == "qwen35_9b":
                axes[1].annotate(name, (m["mean_set_size"], m["by_train_frequency"]["1-20"]["coverage"] * 100),
                                 textcoords="offset points", xytext=(6, 5), fontsize=8, color=col)
    axes[1].axvspan(1.2, 1.5, color="#2E7D6B", alpha=0.08, label="一级：极简高效区")
    axes[1].axvspan(1.65, 2.0, color="#1F618D", alpha=0.08, label="二级：RAPS 均衡区")
    axes[1].axvspan(3.2, 3.7, color="#D9822B", alpha=0.08, label="三级：高敏安全网")
    axes[1].set_xlabel("平均共形候选集合大小（证候数）")
    axes[1].set_ylabel("罕见证候层（训练 1–20 例）覆盖率 (%)")
    axes[1].set_title("B. 三级临床分诊效率–长尾覆盖帕累托前沿（官方盲测）")
    axes[1].legend(frameon=False, fontsize=7.8, loc="lower right")

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig3_conformal_pareto_and_explosion_cn.png")
    plt.close(fig)


def make_fig4(test_data):
    models = test_data["models"]
    strata_order = ["1-20", "21-100", "101-500", "501+"]
    methods = [
        ("thr", "THR"),
        ("raps_deterministic", "RAPS (确定性)"),
        ("raps_randomized", "RAPS (随机化)"),
        ("aps_randomized", "APS (随机化)"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.1), sharey=True)
    x = np.arange(len(strata_order))
    w = 0.2
    cols = ["#5B7C99", "#2E7D6B", "#1B4F43", "#D9822B"]

    for ax, (mkey, title) in zip(axes, [("qwen35_4b", "A. Qwen3.5-4B（官方盲测）"), ("qwen35_9b", "B. Qwen3.5-9B（官方盲测）")]):
        ac = models[mkey]["adaptive_conformal"]
        for i, (vkey, vlbl) in enumerate(methods):
            vals = [ac[vkey]["metrics"]["by_train_frequency"][s]["coverage"] * 100 for s in strata_order]
            ax.bar(x + (i - 1.5) * w, vals, w, label=vlbl, color=cols[i], alpha=0.92)
        ax.axhline(90.0, color="#C0392B", linestyle="--", linewidth=1.2, label="标称覆盖目标 (90%)")
        ax.set_xticks(x)
        ax.set_xticklabels(["1–20\n(罕见层)", "21–100\n(低频层)", "101–500\n(中频层)", "501+\n(高频层)"])
        ax.set_ylim(35, 103)
        ax.set_title(title)
        ax.set_xlabel("训练集证候频次分层")
    axes[0].set_ylabel("经验覆盖率 (%)")
    axes[1].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("图4：官方盲测四档训练频次层条件共形覆盖率（α = 0.10）", fontsize=12, fontweight="bold", y=1.03)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig4_stratum_coverage_heatmap_cn.png")
    plt.close(fig)


def make_fig5(tricm_data):
    tm = tricm_data["models"]
    labels = [lbl for _, lbl, _ in MODEL_ORDER]
    colors = [COLORS[c] for _, _, c in MODEL_ORDER]
    x = np.arange(len(MODEL_ORDER))

    zs_acc = [tm[k]["zero_shot_all"]["accuracy"] * 100 for k, _, _ in MODEL_ORDER]
    zs_cov = [tm[k]["zero_shot_heldout_50pct"]["empirical_coverage"] * 100 for k, _, _ in MODEL_ORDER]
    rc_cov = [tm[k]["recalibrated_thr_heldout_50pct"]["empirical_coverage"] * 100 for k, _, _ in MODEL_ORDER]
    rc_sz = [tm[k]["recalibrated_thr_heldout_50pct"]["mean_set_size"] for k, _, _ in MODEL_ORDER]

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.3))
    ax1 = axes[0]
    ax2 = ax1.twinx()
    ax2.spines["top"].set_visible(False)
    ax1.bar(x, zs_acc, 0.52, color=colors, alpha=0.88, label="零样本准确率 (%)")
    ax2.plot(x, rc_sz, "o-", color=COLORS["accent"], linewidth=2.2, markersize=6.5, label="重校准后 THR 集合（右轴）")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.8)
    ax1.set_ylim(10, 31)
    ax2.set_ylim(25, 112)
    ax1.set_ylabel("TriCM-DF 零样本准确率 (%)")
    ax2.set_ylabel("重校准后 THR 集合大小（越低越好）", color=COLORS["accent"])
    ax1.set_title("A. 跨专科针灸医案泛化表现（TriCM-DF, n=3,482）")
    for i, v in enumerate(zs_acc):
        ax1.text(x[i], v + 0.5, f"{v:.1f}%", ha="center", fontsize=7.5)
    for i, v in enumerate(rc_sz):
        ax2.annotate(f"{v:.1f}", (x[i], v), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=7.5, color=COLORS["accent"], fontweight="bold")

    w = 0.36
    axes[1].bar(x - w / 2, zs_cov, w, color="#C0392B", alpha=0.75, label="冻结 TCM-SD 校准（零样本崩塌）")
    axes[1].bar(x + w / 2, rc_cov, w, color="#2E7D6B", alpha=0.92, label="域内小样本重校准（50% 划分）")
    axes[1].axhline(90.0, color="#222222", linestyle="--", linewidth=1.1, label="标称 90% 目标")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=7.8)
    axes[1].set_ylim(0, 105)
    axes[1].set_ylabel("留出集经验覆盖率 (%)")
    axes[1].set_title("B. 跨专科覆盖率崩塌与小样本重校准恢复")
    axes[1].legend(frameon=False, fontsize=8, loc="center right")

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig5_tricm_cross_specialty_shift_cn.png")
    plt.close(fig)


def make_fig6(test_data):
    fams = test_data["preregistered_families"]
    rows = [
        ("F1: 4B − LinearSVC", fams["F1_paradigm_detection"]["4B_minus_LinearSVC"]),
        ("F1: 4B − SGD LR", fams["F1_paradigm_detection"]["4B_minus_SGD_LR"]),
        ("F1: 4B − RoBERTa-100M", fams["F1_paradigm_detection"]["4B_minus_RoBERTa100M"]),
        ("F2: 2B − 0.8B", fams["F2_homologous_scaling"]["2B_minus_08B"]),
        ("F2: 4B − 2B", fams["F2_homologous_scaling"]["4B_minus_2B"]),
        ("F2: 9B − 4B", fams["F2_homologous_scaling"]["9B_minus_4B"]),
        ("F3: 4B (含检诊 vs 512)", fams["F3_input_completeness"]["4B_det3072_minus_4B_ccdesc512"]),
        ("F3: SVC (+检诊 vs 基线)", fams["F3_input_completeness"]["LinearSVC_det_minus_ccdesc"]),
        ("F3: LR (+检诊 vs 基线)", fams["F3_input_completeness"]["SGD_LR_det_minus_ccdesc"]),
    ]
    y = np.arange(len(rows))
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.9), sharey=True)

    for i, (lbl, r) in enumerate(rows):
        m = r["macro_f1"]
        pt, lo, hi, ph = m["point"] * 100, m["lower"] * 100, m["upper"] * 100, m["p_holm"]
        col = COLORS["llm_best"] if ph < 0.05 else COLORS["muted"]
        axes[0].errorbar(pt, i, xerr=[[pt - lo], [hi - pt]], fmt="o", color=col, capsize=3.5, markersize=6)
        axes[0].text(hi + 0.3, i, f"{pt:+.2f}% (p={ph:.3f})", va="center", fontsize=7.6, color=col, fontweight="bold" if ph < 0.05 else "normal")
    axes[0].axvline(0, color="#333333", linestyle="--", linewidth=0.9)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([r[0] for r in rows], fontsize=8.5)
    axes[0].invert_yaxis()
    axes[0].set_xlim(-7.0, 15.8)
    axes[0].set_xlabel("ΔMacro-F1（%，95% 连通组 Bootstrap 置信区间）")
    axes[0].set_title("A. 主要终点一：ΔMacro-F1")

    for i, (lbl, r) in enumerate(rows):
        m = r["nll"]
        pt, lo, hi, ph = m["point"], m["lower"], m["upper"], m["p_holm"]
        col = COLORS["accent"] if ph < 0.05 else COLORS["muted"]
        axes[1].errorbar(pt, i, xerr=[[pt - lo], [hi - pt]], fmt="s", color=col, capsize=3.5, markersize=6)
        axes[1].text(hi + 0.006, i, f"{pt:+.4f} (p={ph:.3f})", va="center", fontsize=7.6, color=col, fontweight="bold" if ph < 0.05 else "normal")
    axes[1].axvline(0, color="#333333", linestyle="--", linewidth=0.9)
    axes[1].set_xlim(-0.20, 0.115)
    axes[1].set_xlabel("Δ校准后 NLL（< 0 表示候选模型更优，95% CI）")
    axes[1].set_title("B. 主要终点二：Δ校准后 NLL")

    fig.suptitle("图6：预注册三大比较族（F1/F2/F3）连通组配对 Bootstrap 与 Holm-Bonferroni 校正森林图（官方盲测 5,147 组）", fontsize=11.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig6_preregistered_bootstrap_forest_cn.png")
    plt.close(fig)


def main():
    test_data, tricm_data = load_jsons()
    make_fig1(test_data)
    make_fig2(test_data)
    make_fig3(test_data)
    make_fig4(test_data)
    make_fig5(tricm_data)
    make_fig6(test_data)
    print("GENERATED 6 CHINESE FIGURES IN:", FIG_DIR)


if __name__ == "__main__":
    main()
