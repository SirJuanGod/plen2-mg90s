"""Smoketest de la recompensa PID (P(dts) + I(dts) + D(dts)): python ML/test_pid.py"""
import numpy as np

from env import D_FILTER, I_CLAMP, I_PARTS, I_TAUS, PID_GAINS, Env, pi
from evaluate import TRAIN, nothing


def main():
    env = Env(8, TRAIN[:2], seed=3, warp=False, reward="pid")
    classic = Env(8, TRAIN[:2], seed=3, warp=False)
    slots = np.repeat([0, 1], 4)
    for e in (env, classic):
        e.reset(np.arange(e.n), slots=slots)
    assert all(np.all(v[:] == (k == "fresh")) for k, v in env.pid.items()), "reset no limpia el estado PID"
    lam, a = np.exp(-pi.DT / np.array(I_TAUS)), pi.DT / (D_FILTER + pi.DT)
    mine_h, mine_de, last_e = np.zeros((env.n, 2)), np.zeros((env.n, 2)), None
    for t in range(80):
        r, fell, _ = env.step(nothing(env.observe()))
        rc, _, _ = classic.step(nothing(classic.observe()))
        assert set(env.terms) == {"P", "I", "D"}
        for k, v in env.terms.items():
            assert np.all((v > 0) & (v <= 1)), f"{k} fuera de (0, 1]"
        expect = sum(PID_GAINS[k] * v for k, v in env.terms.items())
        assert np.allclose(r[~fell], expect[~fell]), "r != KP P + KI I + KD D"
        # integral de altura recalculada aparte: I_t = lam I_(t-1) + (1 - lam) e_t, saturada
        e_h = env.height - env.height_ref[env.k, env.t]
        mine_h = np.clip(lam * mine_h + (1 - lam) * e_h[:, None], -I_CLAMP * I_PARTS["height"][1], I_CLAMP * I_PARTS["height"][1])
        assert np.allclose(env.pid["height"], mine_h), "integral de altura distinta"
        e = env.pid["e_tilt"].copy()
        raw = np.zeros_like(e) if last_e is None else (e - last_e) / pi.DT
        mine_de = (1 - a) * mine_de + a * raw
        last_e = e
        assert np.allclose(env.pid["de_tilt"], mine_de), "derivada filtrada distinta"
        assert np.all(np.abs(env.pid["joints"]) <= I_CLAMP * I_PARTS["joints"][1] + 1e-12), "anti-windup roto"
    # misma fisica: con acciones nulas la caida es identica en los dos modos (solo cambia la recompensa)
    assert np.array_equal(env.qpos, classic.qpos), "la recompensa cambio la simulacion"
    width = env.critic().shape[1]
    perm, sign = env.critic_mirror()
    assert len(perm) == width and sorted(perm) == list(range(width)), "espejo del critico roto"
    assert width > classic.critic().shape[1]
    env.reset(np.array([0]))
    assert env.pid["fresh"][0] and not env.pid["tilt"][0].any()
    print(f"PID: P, I, D en (0, 1]; r = {PID_GAINS}; integral y derivada coinciden con el calculo aparte; "
          f"critico {width} valores (clasico {classic.critic().shape[1]}) con espejo valido")


if __name__ == "__main__":
    main()
