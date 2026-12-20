"""Cargas en todas las articulaciones durante las coreografias simuladas con la red adoptada.

    python diseno/cargas_mujoco.py --robots 4 --salida diseno/resultados/cargas.npz

Para cada cuerpo con articulacion guarda, en cada paso de control mientras el robot sigue de pie, la fuerza
y el par que su padre le transmite, respecto al origen del cuerpo (punto del eje), en dos marcos: el del
padre (`*_padre`) y el propio (`*_propio`). Unidades: N y N*m. MuJoCo en CPU con robots RANDOM.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "ML"))
from env import RANDOM, Env, pi                                # noqa: E402
from evaluate import TRAIN                                      # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robots", type=int, required=True)
    ap.add_argument("--salida", type=Path, required=True)
    args = ap.parse_args()
    net = pi.Network(ROOT / "src" / "pi" / "policy.npz")
    env = Env(len(TRAIN) * args.robots, TRAIN, seed=321, realism=RANDOM, random_start=False, warp=False, tilt=net.mode)
    m = env.model
    bodies = np.array([b for b in range(1, m.nbody) if m.body_jntnum[b] and m.jnt_type[m.body_jntadr[b]] != 0])
    parents, roots = m.body_parentid[bodies], m.body_rootid[bodies]
    cfrc, xmat = env.b.bind("cfrc_int"), env.xmat
    env.reset(np.arange(env.n), slots=np.repeat(np.arange(len(env.slots)), args.robots))
    alive = np.ones(env.n, bool)
    out = {k: [] for k in ("fuerza_padre", "par_padre", "fuerza_propio", "par_propio")}
    for _ in range(env.length.max() - 1):
        active = alive & (env.t < env.length[env.k] - 1)
        if not active.any():
            break
        _, fell, _ = env.step(net(env.observe()))
        alive &= ~(fell & active)
        ok = active & alive
        c = cfrc[ok][:, bodies]                                # [par; fuerza] del padre sobre el cuerpo, ejes del mundo
        torque_c, force = c[..., :3], c[..., 3:]
        lever = env.com[ok][:, roots] - env.xpos[ok][:, bodies]   # cfrc_int se refiere al subtree_com de la raiz
        torque = torque_c + np.cross(lever, force)             # respecto al origen del cuerpo
        for frame, ids in (("padre", parents), ("propio", bodies)):
            R = xmat[ok][:, ids].reshape(ok.sum(), len(ids), 3, 3)
            out[f"fuerza_{frame}"].append(np.einsum("nbji,nbj->nbi", R, force).astype(np.float32))   # R^T f
            out[f"par_{frame}"].append(np.einsum("nbji,nbj->nbi", R, torque).astype(np.float32))
        env.t[~active] = np.minimum(env.t[~active], env.length[env.k[~active]] - 1)
    out = {k: np.concatenate(v) for k, v in out.items()}
    assert len(out["fuerza_padre"]) > 1000, "muy pocas muestras"
    names = [m.body(b).name for b in bodies]
    np.savez_compressed(args.salida, cuerpos=np.array(names), **out)
    print(f"{len(out['fuerza_padre'])} muestras, de pie al final {alive.mean():.1%}, peso {m.body_mass.sum() * pi.G:.2f} N")
    for i, n in enumerate(names):
        F, T = out["fuerza_padre"][:, i], out["par_padre"][:, i]
        print(f"{n:22s} |F| p99.9 {np.percentile(np.linalg.norm(F, axis=1), 99.9):6.2f} N   "
              f"|T| p99.9 {np.percentile(np.linalg.norm(T, axis=1), 99.9):6.3f} N*m")


if __name__ == "__main__":
    main()
