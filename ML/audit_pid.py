"""Auditoria de las escalas de la recompensa PID frente a los errores reales del robot: python ML/audit_pid.py

Corre la postura fija y la red sobre las coreografias de entrenamiento (robots realistas, semilla fija) y, para cada
error de P, I y D, reporta sus percentiles, el valor del nucleo exp(-(e/escala)^2) en ellos, la fraccion de pasos con
el nucleo saturado (> 0.95, sin gradiente) o muerto (< 0.05) y el AUC para separar los pasos que preceden en
<= 0.5 s a una caida de los que no (0.5 = el error no avisa nada).
"""
import json
from pathlib import Path

import numpy as np

from env import D_FILTER, D_HORIZON, D_PARTS, I_CLAMP, I_PARTS, I_TAUS, P_PARTS, RANDOM, ROOT, Env, pi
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
    out = {}
    for term, parts in PARTS.items():
        for key, (weight, scale) in parts.items():
            e = np.abs(raw[term][key]).reshape(len(label), -1)           # I trae (pasos, 2 memorias)
            k = np.exp(-np.square(e / scale)).mean(-1)
            q = np.percentile(e, [10, 50, 90, 99])
            out[f"{term}.{key}"] = dict(
                escala=scale, peso=weight, p10=q[0], p50=q[1], p90=q[2], p99=q[3],
                k_p50=float(np.exp(-(q[1] / scale) ** 2)), k_p90=float(np.exp(-(q[2] / scale) ** 2)),
                saturado=float((k > 0.95).mean()), muerto=float((k < 0.05).mean()),
                auc=float(auc(-k, label)),                                # nucleo bajo = error alto -> avisa caida
                escala_sugerida=float(q[2] / np.sqrt(np.log(2))))         # pone k(p90) = 0.5
    return out


def main():
    controllers = {"postura fija": nothing}
    policy = ROOT / "src" / "pi" / "policy.npz"
    if policy.exists():
        controllers["red"] = pi.Network(str(policy))
    result = {}
    for name, controller in controllers.items():
        raw, label, standing, h = collect(controller)
        result[name] = dict(de_pie=standing, pasos=len(label), pasos_antes_de_caer=int(label.sum()), parts=report(raw, label))
        print(f"\n{name}: {standing:.1%} de pie, {len(label)} pasos, {label.sum()} a <= {WARN} s de caer")
        print(f"  {'error':14}{'escala':>8}{'p50':>9}{'p90':>9}{'p99':>9}{'k(p50)':>8}{'k(p90)':>8}{'sat':>6}{'muerto':>7}{'AUC':>6}")
        for key, v in result[name]["parts"].items():
            print(f"  {key:14}{v['escala']:8.3f}{v['p50']:9.4f}{v['p90']:9.4f}{v['p99']:9.4f}{v['k_p50']:8.2f}"
                  f"{v['k_p90']:8.2f}{v['saturado']:6.0%}{v['muerto']:7.0%}{v['auc']:6.2f}")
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
