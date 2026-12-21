"""Auditoria de las escalas de la recompensa PID frente a los errores reales del robot: python ML/audit_pid.py

Corre la postura fija y la red sobre las coreografias de entrenamiento (robots realistas, semilla fija) y, para cada
error de P, I y D, reporta sus percentiles, el valor del nucleo exp(-(e/escala)^2) en ellos, la fraccion de pasos con
el nucleo saturado (> 0.95, sin gradiente) o muerto (< 0.05) y el AUC para separar los pasos que preceden en
<= 0.5 s a una caida de los que no (0.5 = el error no avisa nada).
"""
import json
from pathlib import Path

import numpy as np

from env import D_FILTER, D_HORIZON, D_PARTS, I_CLAMP, I_PARTS, I_TAUS, P_PARTS, PID_FLOOR, RANDOM, ROOT, Env, pi
from evaluate import TRAIN, nothing

PARTS = dict(P=P_PARTS, I=I_PARTS, D=D_PARTS)
WARN = 0.5                     # s antes de la caida que cuentan como "va a caer"
SEED, ROBOTS = 123, 4


def auc(score, label):
    """P(score de un paso que precede caida > score de uno que no), por rangos (Mann-Whitney)."""
    order = np.argsort(score, kind="stable")
    ranks = np.empty(len(score))
    ranks[order] = np.arange(1, len(score) + 1)
    pos = label.sum()
    neg = len(label) - pos
    assert pos and neg, "hacen falta pasos de los dos tipos"
    return (ranks[label].sum() - pos * (pos + 1) / 2) / (pos * neg)


def collect(controller):
    env = Env(len(TRAIN) * ROBOTS, TRAIN, seed=SEED, realism=RANDOM, random_start=False, warp=False, reward="pid",
              tilt=getattr(controller, "mode", "vector"))
    env.reset(np.arange(env.n), slots=np.repeat(np.arange(len(TRAIN)), ROBOTS))
    alive, rows, fall_step = np.ones(env.n, bool), [], np.full(env.n, np.inf)
    for step in range(env.length.max() - 1):
        active = alive & (env.t < env.length[env.k] - 1)
        if not active.any():
            break
        _, fell, _ = env.step(controller(env.observe()))
        rows.append((step, np.flatnonzero(active), {t: {k: np.asarray(v)[active] for k, v in d.items()}
                                                    for t, d in env.pid_raw.items()}))
        fall_step[np.flatnonzero(fell & active)] = step
        alive &= ~(fell & active)
        env.t[~active] = np.minimum(env.t[~active], env.length[env.k[~active]] - 1)
    raw = {t: {k: np.concatenate([r[2][t][k] for r in rows]) for k in PARTS[t]} for t in PARTS}
    steps = np.concatenate([np.full(len(r[1]), r[0]) for r in rows])
    ids = np.concatenate([r[1] for r in rows])
    label = (fall_step[ids] - steps) * pi.DT <= WARN
    return raw, label, float(alive.mean()), float(env.height_ref.mean())


def report(raw, label):
    """Percentiles del error medido en escalas (z = |e| / escala, peor eje), nucleo, saturacion, piso y AUC."""
    out = {}
    for term, parts in PARTS.items():
        for key, (weight, scale) in parts.items():
            z = np.abs(raw[term][key] / np.array(scale)).reshape(len(label), -1)   # por eje y memoria
            k = np.exp(-np.square(z)).mean(-1)
            q = np.percentile(z.max(-1), [10, 50, 90, 99])
            out[f"{term}.{key}"] = dict(
                escala=np.atleast_1d(scale).tolist(), peso=weight, z_p10=q[0], z_p50=q[1], z_p90=q[2], z_p99=q[3],
                k_p50=float(np.exp(-q[1] ** 2)), k_p90=float(np.exp(-q[2] ** 2)),
                saturado=float((k > 0.95).mean()), en_piso=float((k <= PID_FLOOR).mean()),
                auc=float(auc(-k, label)))                                # nucleo bajo = error alto -> avisa caida
    return out


def exploring(obs, rng=np.random.default_rng(SEED)):
    """Lo que ve PPO al empezar desde cero: politica nula + ruido gaussiano con init_std = 0.2 (train.py)."""
    return rng.normal(0, 0.2, (len(obs), len(pi.CORRECTED)))


def main():
    controllers = {"postura fija": nothing, "exploracion inicial": exploring}
    policy = ROOT / "src" / "pi" / "policy.npz"
    if policy.exists():
        controllers["red"] = pi.Network(str(policy))
    result = {}
    for name, controller in controllers.items():
        raw, label, standing, h = collect(controller)
        result[name] = dict(de_pie=standing, pasos=len(label), pasos_antes_de_caer=int(label.sum()), parts=report(raw, label))
        print(f"\n{name}: {standing:.1%} de pie, {len(label)} pasos, {label.sum()} a <= {WARN} s de caer")
        print(f"  {'error':12}{'escala':>14}{'z p50':>7}{'z p90':>7}{'z p99':>7}{'k(p50)':>7}{'k(p90)':>7}{'sat':>6}{'piso':>6}{'AUC':>6}")
        for key, v in result[name]["parts"].items():
            print(f"  {key:12}{'/'.join(f'{x:g}' for x in v['escala']):>14}{v['z_p50']:7.2f}{v['z_p90']:7.2f}{v['z_p99']:7.2f}"
                  f"{v['k_p50']:7.2f}{v['k_p90']:7.2f}{v['saturado']:6.0%}{v['en_piso']:6.0%}{v['auc']:6.2f}")
    # constantes fisicas con las que se comparan tau, horizonte y filtro
    omega = np.sqrt(pi.G / h)
    physics = dict(DT=pi.DT, altura_torso=h, omega=float(omega), tiempo_caida_1_over_omega=float(1 / omega),
                   D_HORIZON=D_HORIZON, D_FILTER=D_FILTER, corte_filtro_hz=float(1 / (2 * np.pi * D_FILTER)),
                   nyquist_hz=float(1 / (2 * pi.DT)), I_TAUS=list(I_TAUS), I_TAUS_pasos=[t / pi.DT for t in I_TAUS],
                   I_CLAMP=I_CLAMP)
    result["fisica"] = physics
    print("\n" + "  ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in physics.items()))
    out = Path(__file__).parent / "runs" / "audit_pid.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    print(f"guardado en {out}")


if __name__ == "__main__":
    main()
