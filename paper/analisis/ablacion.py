"""Curriculo contra todo uniforme: mismas 56 coreografias y mismos 32 robots, McNemar pareado. Guarda CSV por coreografia."""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "rl"))
from evaluate import run, mcnemar, TRAIN, HELD_OUT, IDEAL, pi

slots = sorted(TRAIN + sorted(HELD_OUT))                    # Env ordena las coreografias; las filas siguen ese orden
nets = {"curriculo": ROOT / "rl/kaggle_out/corrida_2gpu/policy.npz", "uniforme": ROOT / "rl/kaggle_out/corrida_uniforme/policy.npz"}
res = {k: run(pi.Network(v), slots, 32)[0] for k, v in nets.items()}
ideal = {k: run(pi.Network(v), slots, 1, IDEAL)[0][:, 0] for k, v in nets.items()}
test = np.array([s in HELD_OUT for s in slots])
for name, mask in (("train", ~test), ("test", test)):
    a, b = res["curriculo"][mask], res["uniforme"][mask]
    win, lose, p = mcnemar(a, b)
    print(f"{name}: curriculo {a.mean():.1%} uniforme {b.mean():.1%} | ideal {ideal['curriculo'][mask].mean():.0%} vs "
          f"{ideal['uniforme'][mask].mean():.0%} | curriculo gana {win} pierde {lose} p={p:.2g}")
q = res["curriculo"][~test].mean(1), res["uniforme"][~test].mean(1)
for k, name in ((0, "curriculo"), (1, "uniforme")):
    print(name, f"peor decil de coreografias {np.sort(q[k])[:5].mean():.1%}, desviacion {q[k].std():.3f}, minimo {q[k].min():.0%}")
with open(ROOT / "rl/kaggle_out/corrida_uniforme/ablacion.csv", "w") as f:
    f.write("coreografia,conjunto,curriculo,uniforme,curriculo_ideal,uniforme_ideal\n")
    for i, s in enumerate(slots):
        f.write(f"{s},{'test' if test[i] else 'train'},{res['curriculo'][i].mean():.4f},{res['uniforme'][i].mean():.4f},"
                f"{ideal['curriculo'][i]:.0f},{ideal['uniforme'][i]:.0f}\n")
