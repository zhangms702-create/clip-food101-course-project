"""Draw formal experiment figures from the exported observations."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import PercentFormatter
import numpy as np
from PIL import Image

from formal_common import FOOD, OUTPUT, PROTOCOL, read_csv

FIG = OUTPUT / "figures"
INK = "#214958"
GRID = "#D5E7EA"
DARKBLUE = "#347297"
DARKTEAL = "#21766F"
PALETTE = ["#85C5E6", "#A7D9E6", "#78C9C4", "#B4DEC7"]
FONT = Path("C:/Windows/Fonts/msyh.ttc")
if FONT.is_file():
    fm.fontManager.addfont(FONT)
    plt.rcParams["font.family"] = fm.FontProperties(fname=FONT).get_name()
plt.rcParams.update({
    "font.size": 10.5, "figure.dpi": 150, "savefig.dpi": 260, "text.color": INK,
    "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": GRID,
    "axes.unicode_minus": False, "figure.facecolor": "white", "axes.facecolor": "white",
})


def result(name):
    return json.loads((OUTPUT / f"{name}.json").read_text(encoding="utf-8"))


def save(fig, file):
    fig.savefig(FIG / f"{file}.png", bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)


def axes_style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def architecture():
    fig, ax = plt.subplots(figsize=(9.7, 3.05))
    ax.set(xlim=(0, 10), ylim=(0.55, 3.3))
    ax.axis("off")

    def box(x, y, w, h, label, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.11",
                                    facecolor=color, edgecolor="#A3C9CE", lw=0.9))
        ax.text(x+w/2, y+h/2, label, ha="center", va="center", fontsize=10.5)

    def arrow(x, y, to_x, to_y):
        ax.annotate("", xy=(to_x, to_y), xytext=(x, y),
                    arrowprops={"arrowstyle": "-|>", "lw": 1.4, "color": DARKBLUE})
    pale_blue, pale_green, neutral = "#E7F5FB", "#E4F5ED", "#F1F9FA"
    box(0.14, 2.17, 1.49, .64, "菜品图像\n固定预处理", pale_blue)
    box(2.03, 2.17, 1.78, .64, "冻结的图像编码器\nViT-B/32", pale_blue)
    box(4.24, 2.17, 1.66, .64, "512 维\n归一化图像特征", pale_blue)
    box(0.14, .82, 1.49, .64, "101 个菜名\n固定提示模板", pale_green)
    box(2.03, .82, 1.78, .64, "冻结的文本编码器\nTransformer", pale_green)
    box(4.24, .82, 1.66, .64, "512 维\n归一化文本原型", pale_green)
    box(6.49, 1.43, 1.38, .64, "余弦相似度\n零样本分类", neutral)
    box(6.49, 2.48, 1.38, .64, "线性分类层\n少样本监督", neutral)
    box(8.42, 1.88, 1.38, .64, "统一测试集\n类别排序", "#DDF1ED")
    for y in (2.49, 1.14):
        arrow(1.68, y, 1.98, y)
        arrow(3.87, y, 4.19, y)
    arrow(5.95, 2.60, 6.44, 2.77)
    arrow(5.95, 2.32, 6.44, 1.86)
    arrow(5.95, 1.14, 6.44, 1.64)
    arrow(7.92, 2.74, 8.37, 2.35)
    arrow(7.92, 1.74, 8.37, 2.03)
    save(fig, "01_architecture")


def zero_plot(zero):
    contrasts = zero["contrasts"]
    fig, ax = plt.subplots(figsize=(8.1, 2.65), layout="constrained")
    ax.axvline(0, color=INK, linestyle="--", linewidth=1.0)
    for i, contrast in enumerate(contrasts):
        delta, low, high = (100 * contrast[name] for name in ("delta", "low", "high"))
        ax.errorbar(delta, i, xerr=[[delta - low], [high - delta]],
                    fmt="o", ms=6.5, mfc=PALETTE[i], color=(DARKBLUE, DARKTEAL, DARKBLUE)[i],
                    elinewidth=1.8, capsize=4, zorder=3)
        ax.annotate(f"{delta:+.2f}", (high, i), xytext=(9, 0), textcoords="offset points",
                    va="center", fontweight="bold")
    labels = [f"{item['new']} 对 {item['reference']}" for item in contrasts]
    ax.set_yticks(range(len(contrasts)), labels)
    ax.set_ylim(len(contrasts) - .45, -.55)
    ax.set_xlim(-.5, 3.5)
    ax.set_xticks(np.arange(-.5, 3.51, .5))
    ax.set_xlabel("Top-1 准确率差值（百分点）")
    ax.grid(axis="x", color=GRID, linewidth=.75)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=10)
    save(fig, "02_zero_prompts")


def few_plot(zero, few):
    fig, ax = plt.subplots(figsize=(8.1, 3.65), layout="constrained")
    k = PROTOCOL["shot_counts"]
    x = np.arange(len(k))
    for j, seed in enumerate(PROTOCOL["training_seeds"]):
        y = [100 * next(row["top1"] for row in few["runs"] if row["shots"] == shot and row["seed"] == seed)
             for shot in k]
        ax.scatter(x + (j - 1)*.045, y, color="#A4D8DC", s=22, zorder=3,
                   label="单个抽样种子" if j == 0 else None)
    avg = np.array([100 * few["by_shots"][str(shot)]["top1"]["mean"] for shot in k])
    sd = np.array([100 * few["by_shots"][str(shot)]["top1"]["sd"] for shot in k])
    ax.errorbar(x, avg, yerr=sd, color=DARKTEAL, marker="o", ms=5, lw=2, capsize=3,
                label="少样本均值 ± 样本标准差", zorder=4)
    baseline = max(zero["groups"], key=lambda key: zero["groups"][key]["top1"])
    value = zero["groups"][baseline]["top1"] * 100
    ax.axhline(value, color=DARKBLUE, linestyle="--", lw=1.6,
               label=f"最佳零样本组 {baseline}（{value:.2f}%）")
    for xi, yi in zip(x, avg):
        offset = -14 if 2.5 < value - yi < 6 else 10
        ax.annotate(f"{yi:.2f}%", (xi, yi), xytext=(0, offset), textcoords="offset points",
                    ha="center", fontsize=9.5, color=DARKTEAL)
    ax.set_xticks(x, [str(shot) for shot in k])
    ax.set_xlim(-.3, 3.3)
    ax.set_ylim(max(0, min(avg.min(), value) - 8), min(100, max(avg.max(), value) + 11))
    ax.set_xlabel("每类训练图片数（另有每类 16 张共享验证图）")
    ax.set_ylabel("Top-1 准确率")
    ax.yaxis.set_major_formatter(PercentFormatter())
    ax.legend(loc="lower right", frameon=False, fontsize=8.8)
    axes_style(ax)
    save(fig, "03_shot_curve")


def loss_plot():
    history = read_csv(OUTPUT / "training_history.csv")
    seed = PROTOCOL["training_seeds"][0]
    shots = [PROTOCOL["shot_counts"][0], PROTOCOL["shot_counts"][-1]]
    fig, axes = plt.subplots(1, 2, figsize=(8.35, 3.12), layout="constrained")
    for ax, shot in zip(axes, shots):
        rows = [r for r in history if int(r["seed"]) == seed and int(r["shots"]) == shot]
        x = [int(r["epoch"]) for r in rows]
        ax.plot(x, [float(r["train_objective"]) for r in rows], color=DARKBLUE, lw=1.6, label="训练目标")
        ax.plot(x, [float(r["val_loss"]) for r in rows], color=DARKTEAL, lw=1.6,
                linestyle="--", label="验证交叉熵")
        best = max(rows, key=lambda r: (float(r["val_top1"]), -float(r["val_loss"])))
        ax.axvline(int(best["epoch"]), color="#629F96", lw=1.1, ls=":", label="选定轮次")
        ax.set_title(f"每类 {shot} 张（种子 {seed}）", fontsize=11, color=INK)
        ax.set_xlabel("训练轮次")
        ax.set_ylim(0, 5.25)
        axes_style(ax)
    axes[0].set_ylabel("损失")
    axes[1].legend(loc="upper right", fontsize=8, frameon=False)
    save(fig, "04_loss")


def confusion_plot():
    er = read_csv(OUTPUT / "confusion_pairs.csv")[:3]
    names = list(dict.fromkeys(label for row in er for label in (row["true"], row["predicted"])))
    group = PROTOCOL["error_example_method"]
    source = {r["true_label"]: r for r in read_csv(OUTPUT / f"confusion_{group}.csv")}
    data = np.array([[int(source[a][b]) for b in names] for a in names])
    displayed = [name.replace("_", " ") for name in names]
    scaled = data / 250 * 100
    cmap = LinearSegmentedColormap.from_list("food_cool", ["#F5FBFC", "#BBE3E5", "#66AAA7", "#1A6866"])
    fig, ax = plt.subplots(figsize=(7.15, 4.15), layout="constrained")
    image = ax.imshow(scaled, cmap=cmap, vmin=0, vmax=100)
    ax.set_xticks(np.arange(len(names)), displayed, rotation=32, ha="right", fontsize=8.8)
    ax.set_yticks(np.arange(len(names)), displayed, fontsize=8.8)
    ax.set_xlabel("预测类别")
    ax.set_ylabel("真实类别")
    for row in range(len(names)):
        for col in range(len(names)):
            ax.text(col, row, str(data[row, col]), ha="center", va="center",
                    fontsize=9.5, color="white" if scaled[row, col] > 58 else INK)
    colorbar = fig.colorbar(image, ax=ax, fraction=.05, pad=.035)
    colorbar.ax.yaxis.set_major_formatter(PercentFormatter())
    colorbar.set_label("占该真实类别比例")
    save(fig, "05_confusion")


def cases_plot():
    cases = read_csv(OUTPUT / "error_cases.csv")
    fig, axes = plt.subplots(1, 3, figsize=(8.55, 3.15), layout="constrained")
    for i, (ax, row) in enumerate(zip(axes, cases), 1):
        with Image.open(FOOD / "images" / (row["sample_id"] + ".jpg")) as source:
            picture = source.convert("RGB")
            picture.thumbnail((420, 320))
            ax.imshow(picture)
        ax.set_title(f"样本 {i}   {row['sample_id'].split('/')[1]}", fontsize=9.5)
        ax.set_xlabel(f"真实：{row['true_label'].replace('_', ' ')}\n预测：{row['prediction'].replace('_', ' ')}",
                      fontsize=8.9, color=INK)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#70B4B4")
            sp.set_linewidth(1.2)
    save(fig, "06_cases")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--architecture-only", action="store_true")
    args = parser.parse_args()
    FIG.mkdir(exist_ok=True)
    architecture()
    if not args.architecture_only:
        zero, few = result("zero_results"), result("few_results")
        zero_plot(zero)
        few_plot(zero, few)
        loss_plot()
        confusion_plot()
        cases_plot()


if __name__ == "__main__":
    main()
