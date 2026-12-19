"""Evaluacion final en CPU (MuJoCo) y todos los numeros del paper que dependen de ella.

    python paper/analisis/resultados.py          evalua (unos 12 min) y escribe paper/results.tex y por_rutina.csv
    python paper/analisis/resultados.py --cache  reutiliza la evaluacion guardada en evaluacion_cpu.npz

Mismos 32 robots aleatorios por coreografia para postura fija, PD (ML/pd.npy) y red (src/pi/policy.npz), y un robot ideal.
Pruebas: McNemar por pares (rutina, robot), solo descriptivo; la inferencia toma la coreografia como unidad
(Wilcoxon pareado e intervalo bootstrap del 95 % de la diferencia media), porque los robots de una rutina no son
independientes entre si.
"""
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ML"))
from evaluate import HELD_OUT, IDEAL, PD_FILE, TRAIN, mcnemar, nothing, pd, pi, run  # noqa: E402

RUN = ROOT / "ML" / "kaggle_out" / "corrida_2gpu"
CACHE = RUN / "evaluacion_cpu.npz"
SLOTS = sorted(TRAIN + sorted(HELD_OUT))                 # Env ordena las coreografias; las filas siguen ese orden
TEST = np.array([s in HELD_OUT for s in SLOTS])
HARD = {"12": "Put down low", "18": "Long dribble", "28": "Ina Bauer L", "2A": "Ina Bauer R", "2D": "Balance on R"}
# PD reajustado en cada coreografia sola (64 robots): 0 % en las cinco; paper/analisis/pd_rutina.py
PD_OWN = {k: 0.0 for k in HARD}


def evaluate():
    if "--cache" in sys.argv and CACHE.exists():
        return dict(np.load(CACHE))
    ctrl = {"fija": nothing, "pd": pd(np.load(PD_FILE)), "red": pi.Network(ROOT / "src" / "pi" / "policy.npz")}
    out = {}
    for name, c in ctrl.items():
        out[name] = run(c, SLOTS, 32)[0]
        out[name + "_ideal"] = run(c, SLOTS, 1, IDEAL)[0][:, 0]
        print(name, f"{out[name][~TEST].mean():.3f} / {out[name][TEST].mean():.3f}", flush=True)
    np.savez(CACHE, **out)
    return out


def bootstrap(diff, n=20000, seed=0):
    idx = np.random.default_rng(seed).integers(len(diff), size=(n, len(diff)))
    return np.percentile(diff[idx].mean(1), [2.5, 97.5])


def sci(p):
    """p en LaTeX: 0.016 o 1.1\\times10^{-7}."""
    if p >= 1e-3:
        return f"{p:.2g}"
    m, e = f"{p:.1e}".split("e")
    return rf"{m}{{\times}}10^{{{int(e)}}}"


def main():
    r = evaluate()
    pct = lambda x: f"{100 * x:.1f}\\%"
    macros = {}
    for tag, mask in (("Train", ~TEST), ("Held", TEST)):
        for name, key in (("fixed", "fija"), ("pd", "pd"), ("policy", "red")):
            macros[f"RES{name}{tag}"] = pct(r[key][mask].mean())
            macros[f"ID{name}{tag}"] = f"{100 * r[key + '_ideal'][mask].mean():.0f}\\%"
        win, lose, p = mcnemar(r["red"][mask], r["pd"][mask])
        macros.update({f"MNwin{tag}": win, f"MNlose{tag}": lose, f"MNp{tag}": sci(p)})
        diff = r["red"][mask].mean(1) - r["pd"][mask].mean(1)
        lo, hi = bootstrap(diff)
        macros.update({f"CHdiff{tag}": f"{100 * diff.mean():.1f}", f"CHlo{tag}": f"{100 * lo:.1f}",
                       f"CHhi{tag}": f"{100 * hi:.1f}", f"CHp{tag}": sci(wilcoxon(r["red"][mask].mean(1), r["pd"][mask].mean(1)).pvalue),
                       f"CHwin{tag}": int((diff > 0).sum()), f"CHtie{tag}": int((diff == 0).sum()), f"CHloss{tag}": int((diff < 0).sum())})
    for name, key in (("fixed", "fija"), ("pd", "pd"), ("policy", "red")):
        macros[f"GAP{name}"] = f"{100 * (r[key + '_ideal'][~TEST].mean() - r[key][~TEST].mean()):.0f}"
    falls_ideal = [s for s, ok in zip(SLOTS, r["fija_ideal"]) if not ok]
    macros["NidealFalls"] = len(falls_ideal)
    rate = {k: dict(zip(SLOTS, r[k].mean(1))) for k in ("fija", "pd", "red")}
    rows = [rf"{n} ({k}) & {100 * rate['fija'][k]:.0f}\% & {100 * rate['pd'][k]:.0f}\% & {100 * PD_OWN[k]:.0f}\% & "
            rf"{100 * rate['red'][k]:.0f}\% & {'stand' if r['fija_ideal'][SLOTS.index(k)] else 'fall'}/"
            rf"{'stand' if r['red_ideal'][SLOTS.index(k)] else 'fall'} \\" for k, n in HARD.items()]
    hard_policy = [100 * rate["red"][k] for k in HARD]
    macros["HardRange"] = f"{min(hard_policy):.0f}--{max(hard_policy):.0f}\\%"
    macros["HardPDmax"] = f"{max(100 * rate['pd'][k] for k in HARD):.0f}\\%"
    lines = ["% Generado por paper/analisis/resultados.py desde ML/kaggle_out/corrida_2gpu/evaluacion_cpu.npz; no editar a mano."]
    lines += [rf"\newcommand{{\{k}}}{{{v}}}" for k, v in macros.items()]
    lines.append(r"\newcommand{\HardRows}{" + "\n".join(rows) + "}")
    (ROOT / "paper" / "results.tex").write_text("\n".join(lines) + "\n")
    with open(RUN / "por_rutina.csv", "w") as f:
        keys = ["fija", "pd", "red", "fija_ideal", "pd_ideal", "red_ideal"]
        f.write("coreografia,conjunto," + ",".join(keys) + "\n")
        for i, s in enumerate(SLOTS):
            vals = [r[k][i].mean() if r[k].ndim == 2 else r[k][i] for k in keys]
            f.write(f"{s},{'test' if TEST[i] else 'train'}," + ",".join(f"{v:.4f}" for v in vals) + "\n")
    print("\n".join(lines[1:]))
    print("caen en el robot ideal sin control:", " ".join(falls_ideal))


if __name__ == "__main__":
    main()
