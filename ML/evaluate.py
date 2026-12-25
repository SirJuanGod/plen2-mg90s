"""
    python ML/evaluate.py           postura fija, PD optimizado y red
    python ML/evaluate.py --tune    vuelve a ajustar el PD
    python ML/evaluate.py --check   con GPU: cae igual en MuJoCo Warp que en MuJoCo?
"""
import argparse
import math
from pathlib import Path

import numpy as np
from env import EXCLUDED, IDEAL, RANDOM, ROOT, Env, pi, plen

TRAIN = [k for k in plen.motions() if k not in EXCLUDED]
PD_FILE = Path(__file__).parent / "pd.npy"
PD_UNITS = np.tile([4, 10, 14, 14, 14, 10], 2)            # grados por unidad con los que se optimizo pd.npy
PITCH = np.array([0, 0, 1, 0, 0, 0, 0, 0, -1, 0, 0, 0.]), np.array([0, 0, 0, 0, 1, 0, 0, 0, 0, 0, -1, 0.])
ROLL = np.array([0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0.]), np.array([0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1.])


def nothing(obs):
    return np.zeros((len(obs), len(pi.CORRECTED)))


def pd(gains):
    def act(obs):
        tilt, gyro = obs[:, -3:-1], obs[:, (pi.HISTORY - 1) * 6 + 3:(pi.HISTORY - 1) * 6 + 5]
        g = np.atleast_2d(gains).reshape(-1, 2, 2, 2)
        out = 0
        for k, (axes, t, w) in enumerate(((PITCH, tilt[:, 0], gyro[:, 1]), (ROLL, tilt[:, 1], gyro[:, 0]))):
            for j, joint in enumerate(axes):
                out = out + (g[:, k, j, 0] * t + g[:, k, j, 1] * w)[:, None] * joint
        return out * PD_UNITS / pi.MAX_FIX
    return act


def run(controller, slots, robots=16, realism=RANDOM, seed=123, warp=None):
    env = Env(len(slots) * robots, slots, seed=seed, realism=realism, random_start=False, warp=warp)
    env.reset(np.arange(env.n), slots=np.repeat(np.arange(len(env.slots)), robots))
    alive, sums, steps = np.ones(env.n, bool), np.zeros((7, env.n)), np.zeros(env.n)
    for _ in range(env.length.max() - 1):
        active = alive & (env.t < env.length[env.k] - 1)
        if not active.any():
            break
        _, fell, _ = env.step(controller(env.observe()))
        sums += np.where(active, [env.terms["posture"], np.abs(env.prev[:, 0] * pi.MAX_FIX).mean(-1), env.terms["jerk"],
                                 env.error.mean(-1) * 1000, (2 * env.terms["ghost"] + env.terms["legs"] + env.terms["pace"]) / 4 * (env.gap > 0), env.gap <= 0,
                                 env.miss], 0)
        steps += active
        alive &= ~(fell & active)
        env.t[~active] = np.minimum(env.t[~active], env.length[env.k[~active]] - 1)
    shape = (len(env.slots), robots)
    mark = (sums[4] / (env.length[env.k] - 1)).reshape(shape)  # nota: lo que sigue a la caida cuenta cero, y los pasos con los pies tocandose tambien
    return alive.reshape(shape), dict(
        zip(("postura", "correccion_grados", "tirones", "error_fantasma_mm"), (sums[:4] / steps.clip(1)).mean(-1))) | {
        "pies_juntos": sums[5].sum() / steps.sum(), "nota": mark.mean(),
        "error_piernas_grados": float(np.degrees(np.sqrt(sums[6].sum() / steps.sum())))}


def validate(path):
    """Nota frente al fantasma, de 0 a 1: mitad puntos del cuerpo, un cuarto angulos y un cuarto velocidad de las piernas. Castiga caerse y juntar los pies."""
    return float(run(pi.Network(path), TRAIN, 12, seed=777)[1]["nota"])


def mcnemar(a, b):
    win, lose = int((a & ~b).sum()), int((b & ~a).sum())
    n = win + lose
    return win, lose, min(1.0, 2 * sum(math.comb(n, k) for k in range(max(win, lose), n + 1)) / 2 ** n) if n else 1.0


def tune(rounds=12, people=16, robots=3):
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
    ap.add_argument("--comparar", nargs="+", help="mide estas redes con robots nuevos; la primera es la referencia")
    ap.add_argument("--validar", help="solo imprime la nota de esta red (la validacion de train.py)")
    args = ap.parse_args()
    if args.comparar:
        first = None
        for path in args.comparar:
            alive, extra = run(pi.Network(path), TRAIN, args.robots, seed=4242)
            first = alive if first is None else first
            win, lose, p = mcnemar(alive, first)
            print(f"{path}\n  {alive.mean():.1%} de pie   " + "  ".join(f"{k} {v:.3f}" for k, v in extra.items()) +
                  f"   contra la primera: gana {win}, pierde {lose}, p = {p:.1e}\n  peores: " +
                  "  ".join(f"{TRAIN[i]} {alive[i].mean():.0%}" for i in np.argsort(alive.mean(1))[:8]), flush=True)
        return
    if args.validar:
        print(validate(args.validar))
        return
    if args.check:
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
    print(f"\ncoreografias ({len(TRAIN)}), {args.robots} robots realistas")
    results = {}
    for name, controller in controllers.items():
        results[name], extra = run(controller, TRAIN, args.robots)
        ideal = run(controller, TRAIN, 1, IDEAL)[0].mean()
        print(f"  {name:15}{results[name].mean():6.1%} de pie   (robot ideal {ideal:4.0%})   " +
              "  ".join(f"{k} {v:.2f}" for k, v in extra.items()), flush=True)
    names = list(results)
    for a, b in zip(names[1:], names):
        win, lose, p = mcnemar(results[a], results[b])
        print(f"  {a} contra {b}: gana {win}, pierde {lose}, p = {p:.1e}")


if __name__ == "__main__":
    main()
