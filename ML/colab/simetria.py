"""Coreografias de un pie y error espejo de una red: python ML/colab/simetria.py <red.npz> [<red.npz> ...]

Para cada red: % de pie en 28/2A (Ina Bauer izq/der) y 2B/2D (equilibrio izq/der, 2B nunca vista), 64 robots realistas
cada una, y la perdida espejo MSE(pi(M o), M pi(o)) en estados de entrenamiento (semilla 1 antes del espejo: 0.38).
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from env import RANDOM, Env, pi                                       # noqa: E402
from evaluate import TRAIN, run                                       # noqa: E402
from train import mirror_tables                                       # noqa: E402

ONE_FOOT = ("28", "2A", "2B", "2D")


def mirror_error(net, steps=60):
    env = Env(len(TRAIN) * 2, TRAIN, seed=3, realism=RANDOM, random_start=True, warp=False, tilt=net.mode)
    (pa, sa), _, (pf, sf) = mirror_tables(env)
    pa, sa, pf, sf = map(np.asarray, (pa, sa, pf, sf))
    errors = []
    for _ in range(steps):
        obs = env.observe()
        act = net(obs)
        errors.append(((net(obs[:, pa] * sa) - act[:, pf] * sf) ** 2).mean())
        _, fell, _ = env.step(act)
        env.reset(np.flatnonzero(fell | (env.t >= env.length[env.k] - 1)))
    return float(np.mean(errors))


for path in sys.argv[1:]:
    net = pi.Network(path)
    feet = "  ".join(f"{slot} {run(net, [slot], 64, seed=11)[0].mean():.0%}" for slot in ONE_FOOT)
    print(f"{path}\n  un pie: {feet}\n  perdida espejo MSE {mirror_error(net):.3f}", flush=True)
