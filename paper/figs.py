"""Figuras del paper desde la salida de Kaggle (ML/kaggle_out/corrida_2gpu). python paper/figs.py"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUN = Path(__file__).parent.parent / "ML" / "kaggle_out" / "corrida_2gpu"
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
    """Una columna IEEE: dos paneles de puntos horizontales, 28 coreografias cada uno."""
    data = sorted(rows("por_rutina.csv"), key=lambda r: (float(r["red"]), float(r["pd"])))
    half = (len(data) + 1) // 2
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 4.3), sharex=True)
    for ax, part in zip(axes, (data[:half], data[half:])):
        y = range(len(part))
        for key, (color, marker, label) in SERIES.items():
            ax.plot([100 * float(r[key]) for r in part], y, ls="none", marker=marker, ms=3.6,
                    color=color, mec="white", mew=0.5, label=label)
        ax.set_yticks(y, [r["coreografia"] + ("*" if r["conjunto"] == "test" else "") for r in part], fontsize=6)
        ax.set(xlim=(-6, 106), ylim=(-0.7, len(part) - 0.3), xticks=(0, 50, 100))
        ax.tick_params(axis="x", labelsize=6.5)
        ax.grid(axis="x", color=GRID, lw=0.6)
    fig.supxlabel("Finished standing (%)", fontsize=7.5, y=0.01)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="upper center", ncol=3, fontsize=6.5, handletextpad=0.2,
               columnspacing=0.8)
    fig.tight_layout(rect=(0, 0.02, 1, 0.96), w_pad=0.4)
    fig.savefig(OUT / "fig_per_choreo.pdf")


def quality():
    """Calidad por coreografia durante el entrenamiento: media, percentil 10 y la peor (misma escala, un eje)."""
    import numpy as np
    r = list(csv.reader(open(RUN / "calidad.csv")))
    it = [int(x[0]) for x in r[1:]]
    q = np.array([x[1:] for x in r[1:]], float)
    fig, ax = plt.subplots(figsize=(3.4, 1.8))
    for values, color, label in ((q.mean(1), "#257de0", "mean"), (np.percentile(q, 10, axis=1), "#f47230", "10th percentile"),
                                 (q.min(1), "#00b894", "worst")):
        ax.plot(it, values, color=color, lw=2)
        ax.annotate(label, (it[-1], values[-1]), xytext=(3, 0), textcoords="offset points", va="center", color=INK, fontsize=7)
    ax.set(xlabel="Iteration", ylabel="Quality $Q_c$", ylim=(0, 1), xlim=(0, it[-1] * 1.22))
    ax.grid(axis="y", color=GRID, lw=0.6)
    fig.tight_layout()
    fig.savefig(OUT / "fig_quality.pdf")


def curves():
    """Como en la mayoria de papers de RL: recompensa, caidas y std de la politica; bruto (claro) y suavizado (grueso)."""
    log = rows("log.csv")
    it = [int(r["iteracion"]) for r in log]
    panels = (("recompensa", "Reward / step"), ("caidas_por_min", "Falls / robot-min"), ("std", "Policy std"))
    fig, axes = plt.subplots(3, 1, figsize=(3.4, 3.9), sharex=True)
    for ax, (key, label) in zip(axes, panels):
        raw = [float(r[key]) for r in log]
        smooth, m = [], raw[0]
        for v in raw:                                          # media movil exponencial, como TensorBoard
            m = 0.7 * m + 0.3 * v
            smooth.append(m)
        ax.plot(it, raw, color="#9dc8f7", lw=1)
        ax.plot(it, smooth, color="#257de0", lw=2)
        ax.set_ylabel(label, fontsize=7)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.annotate(f"{raw[-1]:.3g}", (it[-1], smooth[-1]), xytext=(3, 0), textcoords="offset points", va="center",
                    fontsize=7, color=INK)
    axes[-1].set(xlabel="Iteration", xlim=(0, it[-1] * 1.1))
    fig.tight_layout(h_pad=0.4)
    fig.savefig(OUT / "fig_curves.pdf")


curve()
curves()
quality()
if (RUN / "por_rutina.csv").exists():
    per_choreography()
