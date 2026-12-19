"""Para cada rutina dificil: PD global, PD ajustado solo a esa rutina, y robot ideal sin control."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ML"))
from evaluate import run, pd, nothing, PD_FILE, IDEAL

g = np.load(PD_FILE)
for slot in sys.argv[1:]:
    mean, std, rng = g.copy(), np.full(8, 0.8), np.random.default_rng(0)
    for r in range(8):                                     # entropia cruzada, como tune() pero en una sola rutina
        tries = np.vstack([mean, mean + std * rng.normal(size=(11, 8))])
        score = run(pd(np.repeat(tries, 6, 0)), [slot], 72, seed=1000 + r)[0].reshape(12, 6).mean(1)
        best = tries[np.argsort(-score)[:4]]
        mean, std = best.mean(0), best.std(0) + 0.05
    res = {n: run(c, [slot], 64, seed=4242)[0].mean() for n, c in
           (("fija", nothing), ("PD global", pd(g)), ("PD propio", pd(mean)))}
    ideal = {n: run(c, [slot], 1, IDEAL)[0].mean() for n, c in (("fija", nothing), ("PD propio", pd(mean)))}
    print(slot, "  ".join(f"{k} {v:.0%}" for k, v in res.items()),
          "| robot ideal: " + "  ".join(f"{k} {v:.0%}" for k, v in ideal.items()), flush=True)
