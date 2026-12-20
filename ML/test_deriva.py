"""Smoketest del termino drift (integral con olvido de la inclinacion): python ML/test_deriva.py"""
import numpy as np

from env import DRIFT_SIGMA, DRIFT_TAU, Env, pi
from evaluate import TRAIN, nothing


def main():
    env = Env(8, TRAIN[:2], seed=3, warp=False)
    env.reset(np.arange(env.n), slots=np.repeat([0, 1], 4))
    assert np.all(env.drift == 0), "reset no limpia la integral"
    lam, mine = np.exp(-pi.DT / DRIFT_TAU), np.zeros(env.n)
    for _ in range(60):
        env.step(nothing(env.observe()))
        angle = 0.15 * np.sqrt(-np.log(env.terms["posture"].clip(1e-300)))   # posture = exp(-(angulo/0.15)^2)
        mine = lam * mine + (1 - lam) * angle
        d = env.terms["drift"]
        assert np.all((d > 0) & (d <= 1)), "drift fuera de (0, 1]"
    ok = env.terms["posture"] > 1e-12                          # donde posture no satura se puede reconstruir el angulo
    assert np.allclose(env.drift[ok], mine[ok], atol=1e-6), np.abs(env.drift - mine)[ok].max()
    assert np.allclose(env.terms["drift"], np.exp(-(env.drift / DRIFT_SIGMA) ** 2))
    width = env.critic().shape[1]
    perm, sign = env.critic_mirror()
    assert len(perm) == width and sorted(perm) == list(range(width)), "espejo del critico roto"
    env.reset(np.array([0]))
    assert env.drift[0] == 0
    print(f"drift: integral coincide (max error {np.abs(env.drift - mine)[ok][1:].max() if ok.sum() > 1 else 0:.1e}), "
          f"acotado en (0, 1], critico {width} valores con espejo valido")


if __name__ == "__main__":
    main()
