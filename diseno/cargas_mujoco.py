"""Cargas que recibe un soporte en las coreografias simuladas con la red adoptada.

    python diseno/cargas_mujoco.py left_thigh_roll left_thigh_yaw --robots 4

Mide la fuerza y el par que el cuerpo padre (el soporte) transmite al hijo en el eje de la articulacion,
expresados en el marco del cuerpo padre, en cada paso de control mientras el robot sigue de pie.
Unidades: N y N*m. Usa MuJoCo en CPU con robots aleatorizados (RANDOM), como la evaluacion.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "ML"))
from env import RANDOM, Env, pi                                # noqa: E402
from evaluate import TRAIN                                      # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("hijo"), ap.add_argument("padre")
    ap.add_argument("--robots", type=int, required=True)
    ap.add_argument("--salida", type=Path, required=True)
    args = ap.parse_args()
    net = pi.Network(ROOT / "src" / "pi" / "policy.npz")
    env = Env(len(TRAIN) * args.robots, TRAIN, seed=321, realism=RANDOM, random_start=False, warp=False, tilt=net.mode)
    m = env.model
    child, parent = m.body(args.hijo).id, m.body(args.padre).id
    root = m.body_rootid[child]
    cfrc, xmat = env.b.bind("cfrc_int"), env.xmat
    env.reset(np.arange(env.n), slots=np.repeat(np.arange(len(env.slots)), args.robots))
    alive = np.ones(env.n, bool)
    forces, torques = [], []
    for _ in range(env.length.max() - 1):
        active = alive & (env.t < env.length[env.k] - 1)
        if not active.any():
            break
        _, fell, _ = env.step(net(env.observe()))
        alive &= ~(fell & active)
        ok = active & alive
        c = cfrc[:, child]                                     # [par; fuerza] del padre sobre el hijo, en ejes del mundo
        torque_c, force = c[:, :3], c[:, 3:]
        lever = env.com[:, root] - env.xpos[:, child]          # punto de referencia de cfrc_int: subtree_com de la raiz
        torque_joint = torque_c + np.cross(lever, force)       # par respecto al origen del hijo (sobre el eje)
        R = xmat[:, parent].reshape(-1, 3, 3)
        forces.append(np.einsum("nji,nj->ni", R, force)[ok])   # R^T f: al marco del soporte
        torques.append(np.einsum("nji,nj->ni", R, torque_joint)[ok])
        env.t[~active] = np.minimum(env.t[~active], env.length[env.k[~active]] - 1)
    F, T = np.concatenate(forces), np.concatenate(torques)
    assert len(F) > 1000, "muy pocas muestras"
    weight = m.body_mass.sum() * pi.G
    report = dict(muestras=len(F), peso_robot_N=float(weight),
                  fuerza_p999_N=np.percentile(np.abs(F), 99.9, 0).tolist(), fuerza_max_N=np.abs(F).max(0).tolist(),
                  modulo_fuerza_p999_N=float(np.percentile(np.linalg.norm(F, axis=1), 99.9)),
                  par_p999_Nm=np.percentile(np.abs(T), 99.9, 0).tolist(), par_max_Nm=np.abs(T).max(0).tolist(),
                  de_pie=float(alive.mean()))
    args.salida.write_text(json.dumps(report, indent=2))
    np.savez_compressed(args.salida.with_suffix(".npz"), fuerza=F, par=T)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
