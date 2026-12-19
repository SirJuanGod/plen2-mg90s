import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parents[1] / "src" / "pi")]
import policy as pi  # noqa: E402
from env import IDEAL, Env  # noqa: E402
from evaluate import TRAIN  # noqa: E402
from train import mirror_tables  # noqa: E402

rng, n = np.random.default_rng(1), 64
flip_v, flip_s = np.array([1, -1, 1]), np.array([-1, 1, -1])


def unit(x):
    x[:, 2] = np.abs(x[:, 2]) + 1
    return x / np.linalg.norm(x, axis=1, keepdims=True)


for mode in pi.IMU_SIZES:
    (perm, sign), _, _ = mirror_tables(Env(1, TRAIN[:1], seed=0, tilt=mode))
    up, ref, gyro, accel = unit(rng.normal(size=(n, 3))), unit(rng.normal(size=(n, 3))), rng.normal(size=(n, 3)), rng.normal(size=(n, 3))
    a, b = pi.Observer(n, mode), pi.Observer(n, mode)
    a.reset(np.arange(n), up)
    b.reset(np.arange(n), up * flip_v)
    for _ in range(pi.HISTORY):
        a.see(up, gyro, accel)
        b.see(up * flip_v, gyro * flip_s, accel * flip_v)
    preview = np.zeros((n, len(pi.PREVIEW), 18))
    oa, ob = a.observe(preview, ref), b.observe(preview, ref * flip_v)
    assert np.abs(oa[:, perm] * sign - ob).max() < 1e-12, mode
print("espejo del actor correcto en los modos", ", ".join(pi.IMU_SIZES))

# critico: la coreografia 48 es la 47 reflejada; con el robot ideal, sus estados deben ser imagen especular.
# El modelo no es perfectamente simetrico: se exige que la tabla explique cada valor mucho mejor que el signo contrario.
env = Env(2, ["47", "48"], seed=0, realism=IDEAL, random_start=False)
env.reset(np.arange(2), slots=np.arange(2))
perm, sign = env.critic_mirror()
same, opposite = 0, 0
for t in range(40):
    env.step(np.zeros((2, len(pi.CORRECTED))))
    c = env.critic()
    if t >= 3:                                                 # los primeros pasos el robot aun no apoya los pies
        same, opposite = same + np.abs(c[0, perm] * sign - c[1]), opposite + np.abs(c[0, perm] * sign + c[1])
active = opposite > 1e-3
worst = (same / opposite.clip(1e-9))[active].max()
assert worst < 0.6, worst
print(f"espejo del critico correcto ({c.shape[1]} valores, peor cociente {worst:.2f})")
