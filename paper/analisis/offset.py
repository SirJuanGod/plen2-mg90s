"""Hay un ajuste fijo de las 12 articulaciones de pierna (dentro del margen de la red) que salve la rutina?"""
import sys
import numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2] / "rl"))
from evaluate import run, RANDOM
from env import pi

for slot in sys.argv[1:]:
    mean, std, rng = np.zeros(12), np.full(12, 0.5), np.random.default_rng(0)
    for r in range(10):
        tries = np.clip(np.vstack([mean, mean + std * rng.normal(size=(15, 12))]), -1, 1)
        each = np.repeat(tries, 4, 0)
        score = run(lambda obs: each[:len(obs)] * pi.MAX_FIX, [slot], 64, seed=50 + r)[0].reshape(16, 4).mean(1)
        best = tries[np.argsort(-score)[:4]]
        mean, std = best.mean(0), best.std(0) + 0.03
    final = run(lambda obs: np.tile(mean * pi.MAX_FIX, (len(obs), 1)), [slot], 64, seed=4242)[0].mean()
    print(slot, f"mejor intento {score.max():.0%}, ajuste final con robots realistas {final:.0%}, grados",
          np.round(mean * pi.MAX_FIX, 1).tolist(), flush=True)
