"""Графики по журналу GRPO и результатам официального подсчёта dev."""
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def draw():
    history = json.loads(Path("grpo_steps.json").read_text())
    xs = [r["step"] for r in history]
    ys = [mean(r["rewards"]) for r in history]
    fig, ax = plt.subplots(figsize=(8, 3.2), layout="constrained")
    ax.plot(xs, ys, "o-", color="#00796e", lw=2, zorder=3)
    ax.axhline(mean(ys), color="#965220", ls="--", label=f"Среднее {mean(ys):.4f}")
    ax.set(xticks=xs, yticks=[0,.125,.25,.375,.5], ylim=(-.02,.51),
           xlabel="Шаг обучения", ylabel="Средняя награда")
    ax.set_title("GRPO на train  ·  8 решений на шаг", loc="left", fontweight="bold")
    ax.grid(axis="y", alpha=.2)
    ax.legend(frameon=False)
    ax.spines[["right","top"]].set_visible(False)
    fig.savefig("reward_curve.png", dpi=160)
    plt.close(fig)

    metrics = json.loads(Path("metrics.json").read_text())
    fig, ax = plt.subplots(figsize=(8,3), layout="constrained")
    names = ["base","dpo","grpo","dpo_beta"]
    values = [metrics[n]["accuracy"] for n in names]
    bars = ax.barh(["База", "DPO  β = 0,1", "GRPO", "DPO  β = 0,5"], values,
                   height=.56, color=["#566678","#00796e","#c1652e","#80b9ae"])
    ax.bar_label(bars, labels=[f"{v:.2%}  ({sum(metrics[k]['correct'].values())}/300)" for k,v in zip(names,values)], padding=6)
    ax.set_xlim(0,.63)
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis="x",alpha=.2)
    ax.set_axisbelow(True)
    ax.spines[["right","top","left"]].set_visible(False)
    ax.set_title("Точность на dev  ·  Tesla T4", loc="left", fontweight="bold")
    fig.savefig("dev_accuracy.png",dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    draw()
