"""Generate Figure 7 (EN & CN): Raw epoch-by-epoch validation trajectories + Uncalibrated vs. Temperature-Scaled NLL & ECE."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = json.loads((ROOT / "reports/frozen_aggregates/training_trajectories_and_ablations.json").read_text(encoding="utf-8-sig"))

MODELS = [
    ("roberta_100m_chunked", "RoBERTa-100M*", "#D9822B"),
    ("qwen35_08b", "Qwen3.5-0.8B", "#6BAED6"),
    ("qwen35_2b", "Qwen3.5-2B", "#3182BD"),
    ("qwen35_4b", "Qwen3.5-4B", "#1B4F43"),
    ("qwen35_9b", "Qwen3.5-9B", "#C0392B"),
]


def make_fig7(lang="en"):
    if lang == "cn":
        plt.rcParams.update({
            "font.family": "sans-serif",
            "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
            "axes.unicode_minus": False,
        })
        out_path = ROOT / "reports/figures_cn/fig7_training_dynamics_and_calibration_before_after_cn.png"
    else:
        plt.rcParams.update({"font.family": "DejaVu Sans"})
        out_path = ROOT / "reports/figures/fig7_training_dynamics_and_calibration_before_after.png"

    plt.rcParams.update({
        "font.size": 9.2,
        "axes.titlesize": 10.8,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })

    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.2))

    # Panel A: Raw Epoch-by-Epoch Validation Macro-F1
    for key, lbl, col in MODELS:
        eps = DATA[key]["epochs"]
        xs = [e["epoch"] for e in eps]
        ys = [e["macro_f1"] * 100 for e in eps]
        axes[0].plot(xs, ys, "o-", color=col, linewidth=2.0, markersize=5.5, label=lbl)
    axes[0].set_xticks([1, 2, 3, 4, 5])
    axes[0].set_ylim(20, 54)
    if lang == "cn":
        axes[0].set_xlabel("训练轮次 (Epoch)")
        axes[0].set_ylabel("验证集原始 Macro-F1 (%)")
        axes[0].set_title("A. 逐轮次原始收敛轨迹（验证集 n=5,914）")
    else:
        axes[0].set_xlabel("Training Epoch")
        axes[0].set_ylabel("Raw Validation Macro-F1 (%)")
        axes[0].set_title("A. Epoch-by-Epoch Raw Convergence (Val n=5,914)")
    axes[0].legend(frameon=False, fontsize=7.8, loc="lower right")

    # Panel B: Uncalibrated vs Calibrated NLL
    x = np.arange(len(MODELS))
    w = 0.36
    short_lbls = [lbl.replace("Qwen3.5-", "Q3.5\n").replace("RoBERTa-100M*", "RoBERTa\n100M*") for _, lbl, _ in MODELS]
    uncal_nll = [DATA[k]["final_dev"]["uncal_nll"] for k, _, _ in MODELS]
    cal_nll = [DATA[k]["final_dev"]["cal_nll"] for k, _, _ in MODELS]
    temps = [DATA[k]["final_dev"]["temperature"] for k, _, _ in MODELS]

    axes[1].bar(x - w / 2, uncal_nll, w, color="#C0392B", alpha=0.72, label="校准前 (原始)" if lang == "cn" else "Uncalibrated (Raw)")
    axes[1].bar(x + w / 2, cal_nll, w, color="#2E7D6B", alpha=0.92, label="温度缩放校准后" if lang == "cn" else "Temperature-Scaled")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(short_lbls, fontsize=8)
    axes[1].set_ylim(0.55, 1.05)
    for i, (u, c, t) in enumerate(zip(uncal_nll, cal_nll, temps)):
        axes[1].text(x[i] - w / 2, u + 0.012, f"{u:.3f}", ha="center", fontsize=7.0, color="#902018")
        axes[1].text(x[i] + w / 2, c + 0.012, f"{c:.3f}\n(T={t:.2f})", ha="center", fontsize=6.7, color="#1B4F43", fontweight="bold")
    if lang == "cn":
        axes[1].set_ylabel("验证集 NLL（越低越好）")
        axes[1].set_title("B. 独立温度缩放前后 NLL 对比")
    else:
        axes[1].set_ylabel("Validation NLL (lower is better)")
        axes[1].set_title("B. Raw vs. Temperature-Scaled NLL")
    axes[1].legend(frameon=False, fontsize=8, loc="upper left")

    # Panel C: Uncalibrated vs Calibrated ECE
    uncal_ece = [DATA[k]["final_dev"]["uncal_ece"] * 100 for k, _, _ in MODELS]
    cal_ece = [DATA[k]["final_dev"]["cal_ece"] * 100 for k, _, _ in MODELS]
    axes[2].bar(x - w / 2, uncal_ece, w, color="#D9822B", alpha=0.80, label="校准前 (原始)" if lang == "cn" else "Uncalibrated (Raw)")
    axes[2].bar(x + w / 2, cal_ece, w, color="#1B4F43", alpha=0.92, label="温度缩放校准后" if lang == "cn" else "Temperature-Scaled")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(short_lbls, fontsize=8)
    axes[2].set_ylim(0, 12.2)
    for i, (u, c) in enumerate(zip(uncal_ece, cal_ece)):
        axes[2].text(x[i] - w / 2, u + 0.25, f"{u:.1f}%", ha="center", fontsize=7.2, color="#8A4B08")
        axes[2].text(x[i] + w / 2, c + 0.25, f"{c:.2f}%", ha="center", fontsize=7.2, color="#1B4F43", fontweight="bold")
    if lang == "cn":
        axes[2].set_ylabel("期望校准误差 ECE (%)")
        axes[2].set_title("C. 校准前过自信 vs. 校准后误差降 3–8 倍")
    else:
        axes[2].set_ylabel("Expected Calibration Error, ECE (%)")
        axes[2].set_title("C. Raw Overconfidence vs. 3–8× ECE Reduction")
    axes[2].legend(frameon=False, fontsize=8, loc="upper left")

    title = (
        "神经模型刚训练完成时的逐轮次原始收敛轨迹与独立温度缩放校准前后对比（验证集 n=5,914）"
        if lang == "cn"
        else "Raw Epoch-by-Epoch Validation Convergence and Effect of Independent Temperature Scaling (Val n=5,914)"
    )
    fig.suptitle(title, fontsize=11.5, fontweight="bold", y=1.03)
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print("SAVED:", out_path)


if __name__ == "__main__":
    make_fig7("en")
    make_fig7("cn")
