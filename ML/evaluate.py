"""Compara controladores con los mismos robots defectuosos (emparejados) y dice si la diferencia es real.

    python ML/evaluate.py                     sin correccion, PD optimizado y la red de src/pi/policy.npz
    python ML/evaluate.py --tune              vuelve a optimizar el PD (la referencia que la red debe superar)
    python ML/evaluate.py --check             con GPU: cae igual en MuJoCo Warp que en MuJoCo normal?
"""
import argparse
import math
from pathlib import Path

import numpy as np

from env import EXCLUDED, HELD_OUT, IDEAL, RANDOM, ROOT, Env, pi, plen

TRAIN = [k for k in plen.motions() if k not in EXCLUDED | HELD_OUT]
PD_FILE = Path(__file__).parent / "pd.npy"
PD_UNITS = np.tile([4, 10, 14, 14, 14, 10], 2)            # grados por unidad con los que se optimizo pd.npy
PITCH = np.array([0, 0, 1, 0, 0, 0, 0, 0, -1, 0, 0, 0.]), np.array([0, 0, 0, 0, 1, 0, 0, 0, 0, 0, -1, 0.])    # cadera, tobillo
ROLL = np.array([0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0.]), np.array([0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1.])


def nothing(obs):
    return np.zeros((len(obs), len(pi.CORRECTED)))


def pd(gains):
    """Control clasico: cadera y tobillo reaccionan a la inclinacion y a su velocidad. 8 ganancias."""
    def act(obs):
        tilt, gyro = obs[:, -3:-1], obs[:, (pi.HISTORY - 1) * 6 + 3:(pi.HISTORY - 1) * 6 + 5]
        g = np.atleast_2d(gains).reshape(-1, 2, 2, 2)      # una fila para todos, o una por robot
        out = 0
        for k, (axes, t, w) in enumerate(((PITCH, tilt[:, 0], gyro[:, 1]), (ROLL, tilt[:, 1], gyro[:, 0]))):
            for j, joint in enumerate(axes):
                out = out + (g[:, k, j, 0] * t + g[:, k, j, 1] * w)[:, None] * joint
        return out * PD_UNITS / pi.MAX_FIX
    return act


def run(controller, slots, robots=16, realism=RANDOM, seed=123, warp=None):
    """Cada coreografia con cada robot. Devuelve si acabo de pie (coreografias, robots) y otras medidas."""
    env = Env(len(slots) * robots, slots, seed=seed, realism=realism, random_start=False, warp=warp)
    env.reset(np.arange(env.n), slots=np.repeat(np.arange(len(env.slots)), robots))
    alive, sums, steps = np.ones(env.n, bool), np.zeros((3, env.n)), np.zeros(env.n)
    for _ in range(env.length.max() - 1):
        active = alive & (env.t < env.length[env.k] - 1)
        if not active.any():
            break
        _, fell, _ = env.step(controller(env.observe()))
        sums += np.where(active, [env.terms["posture"], np.abs(env.prev[:, 0] * pi.MAX_FIX).mean(-1), env.terms["jerk"]], 0)
        steps += active
        alive &= ~(fell & active)
        env.t[~active] = np.minimum(env.t[~active], env.length[env.k[~active]] - 1)
    shape = (len(env.slots), robots)
    return alive.reshape(shape), dict(zip(("postura", "correccion_grados", "tirones"), (sums / steps.clip(1)).mean(-1)))


def mcnemar(a, b):
    """Probabilidad de ver tanta ventaja de a sobre b (o al reves) por azar; prueba exacta con pares discordantes."""
    win, lose = int((a & ~b).sum()), int((b & ~a).sum())
    n = win + lose
    return win, lose, min(1.0, 2 * sum(math.comb(n, k) for k in range(max(win, lose), n + 1)) / 2 ** n) if n else 1.0


def tune(rounds=12, people=16, robots=3):
    """Busqueda por entropia cruzada de las 8 ganancias, en las coreografias de entrenamiento (parte de pd.npy si existe)."""
    mean = np.load(PD_FILE) if PD_FILE.exists() else np.zeros(8)
    std, rng = np.full(8, 0.8), np.random.default_rng(0)
    for r in range(rounds):
        tries = np.vstack([mean, mean + std * rng.normal(size=(people - 1, 8))])
        each = np.tile(np.repeat(tries, robots, 0), (len(TRAIN), 1))
        score = run(pd(each), TRAIN, people * robots, seed=1000 + r)[0].mean(0).reshape(people, robots).mean(1)
        best = tries[np.argsort(-score)[:4]]
        mean, std = best.mean(0), best.std(0) + 0.05
        print(f"ronda {r}: mejor {score.max():.3f}, media actual {score[0]:.3f}", flush=True)
        np.save(PD_FILE, mean)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--policy", default=str(ROOT / "src" / "pi" / "policy.npz"))
    ap.add_argument("--robots", type=int, default=32)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if args.check:                                         # mismos robots; las trayectorias divergen, las tasas no deberian
        a, b = run(nothing, TRAIN, 8, warp=False)[0], run(nothing, TRAIN, 8, warp=True)[0]
        win, lose, p = mcnemar(b, a)
        print(f"postura fija: MuJoCo {a.mean():.1%} de pie, MuJoCo Warp {b.mean():.1%} (Warp gana {win}, pierde {lose}, p = {p:.2f})")
        return
    if args.tune:
        tune()
    controllers = {"postura fija": nothing}
    if PD_FILE.exists():
        controllers["PD optimizado"] = pd(np.load(PD_FILE))
    if Path(args.policy).exists():
        controllers["red"] = pi.Network(args.policy)
    for title, slots in (("coreografias de entrenamiento", TRAIN), ("coreografias que nunca vio", sorted(HELD_OUT))):
        print(f"\n{title} ({len(slots)}), {args.robots} robots realistas")
        results = {}
        for name, controller in controllers.items():
            results[name], extra = run(controller, slots, args.robots)
            ideal = run(controller, slots, 1, IDEAL)[0].mean()
            print(f"  {name:15}{results[name].mean():6.1%} de pie   (robot ideal {ideal:4.0%})   " +
                  "  ".join(f"{k} {v:.2f}" for k, v in extra.items()), flush=True)
        names = list(results)
        for a, b in zip(names[1:], names):
            win, lose, p = mcnemar(results[a], results[b])
            print(f"  {a} contra {b}: gana {win}, pierde {lose}, p = {p:.1e}")


if __name__ == "__main__":
    main()
