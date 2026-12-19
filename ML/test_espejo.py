import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parents[1] / "src" / "pi")]
import policy as pi  # noqa: E402
from env import Env  # noqa: E402
from evaluate import TRAIN  # noqa: E402
from train import mirror_tables  # noqa: E402

joints, rng, n = Env(1, TRAIN[:1], seed=0).joints, np.random.default_rng(1), 64
flip_v, flip_s = np.array([1, -1, 1]), np.array([-1, 1, -1])


def unit(x):
    x[:, 2] = np.abs(x[:, 2]) + 1
    return x / np.linalg.norm(x, axis=1, keepdims=True)


for mode in ("vector", "angles"):
    (perm, sign), _, _ = mirror_tables(joints, mode)
    up, ref, gyro = unit(rng.normal(size=(n, 3))), unit(rng.normal(size=(n, 3))), rng.normal(size=(n, 3))
    a, b = pi.Observer(n, mode), pi.Observer(n, mode)
    a.reset(np.arange(n), up)
    b.reset(np.arange(n), up * flip_v)
    for _ in range(pi.HISTORY):
        a.see(up, gyro)
        b.see(up * flip_v, gyro * flip_s)
    preview = np.zeros((n, len(pi.PREVIEW), 18))
    oa, ob = a.observe(preview, ref), b.observe(preview, ref * flip_v)
    assert np.abs(oa[:, perm] * sign - ob).max() < 1e-12, mode
print("espejo correcto en los dos modos")
