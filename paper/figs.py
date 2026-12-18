"""Figuras del paper desde la salida de Kaggle (rl/kaggle_out/corrida_2gpu). python paper/figs.py"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUN = Path(__file__).parent.parent / "rl" / "kaggle_out" / "corrida_2gpu"
OUT = Path(__file__).parent
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = {"fija": ("#257de0", "o", "Open loop"), "pd": ("#f47230", "s", "Optimized PD"), "red": ("#00b894", "^", "Residual policy")}
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})


def rows(name):
    return list(csv.DictReader(open(RUN / name)))


def curve():
    log = [r for r in rows("log.csv") if int(r["iteracion"]) % 100 == 99]
    x, y = [float(r["minutos"]) for r in log], [100 * float(r["validacion"]) for r in log]
    fig, ax = plt.subplots(figsize=(3.4, 1.9))
    ax.plot(x, y, color=SERIES["red"][0], lw=2, marker="^", ms=5)
    ax.annotate(f"{y[-1]:.1f}%", (x[-1], y[-1]), xytext=(-4, -12), textcoords="offset points", ha="right", color=INK)
    ax.set(xlabel="Training time on two T4 GPUs (min)", ylabel="Finished standing (%)", ylim=(0, 100))
    ax.grid(axis="y", color=GRID, lw=0.6)
    fig.tight_layout()
    fig.savefig(OUT / "fig_curve.pdf")


def per_choreography():
    data = sorted(rows("por_rutina.csv"), key=lambda r: (float(r["red"]), float(r["pd"])))
    fig, ax = plt.subplots(figsize=(7.1, 2.3))
    for key, (color, marker, label) in SERIES.items():
        ax.plot(range(len(data)), [100 * float(r[key]) for r in data], ls="none", marker=marker, ms=4.5,
                color=color, mec="white", mew=0.6, label=label)
    ax.set_xticks(range(len(data)), [r["coreografia"] + ("*" if r["conjunto"] == "test" else "") for r in data],
                  rotation=90, fontsize=6)
    ax.set(ylabel="Finished standing (%)", ylim=(-4, 104), xlim=(-0.8, len(data) - 0.2))
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    fig.tight_layout()
    fig.savefig(OUT / "fig_per_choreo.pdf")


curve()
if (RUN / "por_rutina.csv").exists():
    per_choreography()
