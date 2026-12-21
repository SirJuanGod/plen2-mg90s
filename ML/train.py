"""
    python ML/train.py --hours 1              guarda la mejor en src/pi/policy.npz
    python ML/train.py --hours 1 --resume     sigue desde ML/runs/<name>/last.pt
    torchrun --standalone --nproc_per_node=2 ML/train.py --hours 1
"""
import argparse
import csv
import os
import time
from pathlib import Path

import numpy as np
import torch
from rsl_rl.env import VecEnv
from rsl_rl.runners import OnPolicyRunner
from tensordict import TensorDict
from torch import nn

from env import ROOT, Env, pi
from evaluate import TRAIN, run

RUNS = Path(__file__).parent / "runs"
RANK, WORLD = int(os.environ.get("LOCAL_RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
DEVICE = f"cuda:{RANK}" if torch.cuda.is_available() else "cpu"


def mirror_tables(env):
    def block(names):
        other = [names.index(j.replace("left", "@").replace("right", "left").replace("@", "right")) for j in names]
        return np.array(other), -np.ones(len(names))

    def join(parts):
        perm, sign, at = [], [], 0
        for p, s in parts:
            perm.append(np.asarray(p) + at)
            sign.append(np.asarray(s, float))
            at += len(p)
        return np.concatenate(perm), np.concatenate(sign)

    vector, spin = ([0, 1, 2], [1, -1, 1]), ([0, 1, 2], [-1, 1, -1])
    # en ejes del MPU6050 (X = izquierda, Y = abajo, Z = atras) el espejo invierte la inclinacion lateral
    seen, imu = (vector, [vector, spin]) if env.eyes.mode == "vector" else (([0, 1], [1, -1]), [([0, 1], [1, -1]), ([0, 1, 2], [1, -1, -1])])
    if env.eyes.mode == "imu":
        imu.append(([0, 1, 2], [-1, 1, 1]))
    fix, body = block(pi.CORRECTED), block(env.joints)
    actor = join(imu * pi.HISTORY + [fix] * pi.HISTORY + [body] * len(pi.PREVIEW) + [seen])
    return actor, env.critic_mirror(), fix


class PlenEnv(VecEnv):

    def __init__(self, n, seed, tilt, reward):
        self.env = e = Env(n, TRAIN, seed=seed, tilt=tilt, reward=reward)
        self.num_envs, self.num_actions, self.device, self.cfg = n, len(pi.CORRECTED), DEVICE, {}
        self.max_episode_length = int(e.length.max())
        self.episode_length_buf = torch.zeros(n, dtype=torch.long, device=DEVICE)
        self.tables = [(torch.as_tensor(p, device=DEVICE), torch.as_tensor(s, dtype=torch.float32, device=DEVICE))
                       for p, s in mirror_tables(e)]
        e.focus[:] = RANK % 2 == 1 if WORLD > 1 else np.arange(n) % 2 == 1
        self.quality = np.full(len(e.slots), 0.5)
        self.seen = np.zeros((2, len(e.slots)))
        self.posture = np.zeros((2, n))
        self.totals = dict(reward=0.0, falls=0.0, steps=0, **{k: 0.0 for k in e.weights})
        e.step(np.zeros((n, self.num_actions)))

    def tensor(self, x):
        return torch.as_tensor(x, dtype=torch.float32, device=DEVICE)

    def get_observations(self):
        e = self.env
        return TensorDict({"policy": self.tensor(e.observe()), "privileged": self.tensor(e.critic()).clamp(-10, 10)},
                          batch_size=[self.num_envs], device=DEVICE)

    def step(self, actions):
        e = self.env
        reward, fell, over = e.step(actions.cpu().numpy())
        ended = fell | over                                    # acabar la coreografia no es fracasar: rsl_rl lo estima
        self.posture += [e.upright, np.ones(e.n)]
        done = np.where(fell, 0, self.posture[0] / self.posture[1])[ended]
        np.add.at(self.seen, (slice(None), e.k[ended]), [done, np.ones(len(done))])
        self.posture[:, ended] = 0
        e.reset(np.flatnonzero(ended))
        self.episode_length_buf += 1
        self.episode_length_buf[torch.as_tensor(ended, device=DEVICE)] = 0
        t = self.totals
        t["reward"], t["falls"], t["steps"] = t["reward"] + reward.mean() / 5, t["falls"] + fell.sum(), t["steps"] + 1
        for key, value in e.terms.items():
            t[key] += e.weights[key] * float(np.nanmean(value))
        return self.get_observations(), self.tensor(reward / 5), torch.as_tensor(ended, device=DEVICE), {"time_outs": self.tensor(over)}

    def level(self):
        seen = torch.as_tensor(self.seen, dtype=torch.float32, device=DEVICE)
        if WORLD > 1:
            torch.distributed.all_reduce(seen)
        total, count = seen.cpu().numpy().astype(float)
        self.quality += (1 - 0.98 ** count) * (total / count.clip(1) - self.quality)
        self.seen[:] = 0
        self.env.odds = odds(self.quality)


def odds(quality, most=0.10):
    p = np.clip(np.percentile(quality, 90) - quality, 0.01, None)
    for _ in range(50):
        p = np.minimum(p / p.sum(), most)
    return p / p.sum()


def mirror(env, obs=None, actions=None):
    (pa, sa), (pc, sc), (pf, sf) = env.tables
    if obs is not None:
        flipped = TensorDict({"policy": obs["policy"][:, pa] * sa, "privileged": obs["privileged"][:, pc] * sc},
                             batch_size=obs.batch_size, device=obs.device)
        obs = torch.cat([obs, flipped])
    if actions is not None:
        actions = torch.cat([actions, actions[:, pf] * sf])
    return obs, actions


CONFIG = dict(
    num_steps_per_env=24, save_interval=10 ** 9, obs_groups={"actor": ["policy"], "critic": ["policy", "privileged"]},
    algorithm=dict(class_name="PPO", optimizer="adamw", num_learning_epochs=4, num_mini_batches=4, clip_param=0.2, gamma=0.985, lam=0.95,
                   value_loss_coef=1.0, entropy_coef=0.002, learning_rate=5e-4, max_grad_norm=1.0, schedule="adaptive",
                   desired_kl=0.012, symmetry_cfg=dict(use_data_augmentation=True, data_augmentation_func=mirror)),
    actor=dict(class_name="MLPModel", hidden_dims=[256, 128], activation="elu", obs_normalization=True,
               distribution_cfg=dict(class_name="GaussianDistribution", init_std=0.2, std_range=(0.03, 0.4))),
    critic=dict(class_name="MLPModel", hidden_dims=[256, 256], activation="elu", obs_normalization=True))


def export(runner, path, mode):
    actor = runner.alg.get_policy()
    norm = actor.obs_normalizer
    linear = [layer for layer in actor.mlp if isinstance(layer, nn.Linear)]
    np.savez(path, mean=norm.mean.cpu().numpy(), std=(norm.std + norm.eps).cpu().numpy(),
             **{f"w{i}": l.weight.detach().cpu().numpy() for i, l in enumerate(linear)},
             **{f"b{i}": l.bias.detach().cpu().numpy() for i, l in enumerate(linear)}, mode=np.array(mode))


WARMUP = 100


def validate(path):
    return float(run(pi.Network(path), TRAIN, 32, seed=777)[0].mean())


class TimeUp(Exception):
    pass


def make(envs, seed, tilt, reward):
    if DEVICE != "cpu":
        import warp as wp
        wp.set_device(DEVICE)
    torch.manual_seed(seed + 1000 * RANK)
    env = PlenEnv(envs, seed + 1000 * RANK, tilt, reward)
    runner = OnPolicyRunner(env, CONFIG, log_dir=None, device=DEVICE)
    norm = runner.alg.get_policy().obs_normalizer
    norm.forward = lambda x, f=norm.forward: f(x).clamp(-5, 5)     # igual que pi.Network en la Raspberry
    return env, runner


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hours", type=float, default=1.0)
    ap.add_argument("--iters", type=int, default=0, help="iteraciones maximas de esta corrida (0: solo limite de tiempo)")
    ap.add_argument("--patience", type=int, default=10, help="validaciones seguidas sin mejora antes de parar (0: nunca)")
    ap.add_argument("--empeora", type=float, default=0.0,
                    help="para si la validacion cae mas que esto bajo la mejor (0.02 = 2 puntos, ~3 errores estandar; 0: nunca)")
    ap.add_argument("--espejo", type=float, default=0.0,
                    help="peso de la perdida espejo (MSE entre pi(M o) y M pi(o)): obliga a la red a ser simetrica izq/der")
    ap.add_argument("--envs", type=int, default=512 if DEVICE == "cpu" else 4096, help="robots por GPU")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default="base")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--warmup", type=int, help=f"iteraciones con el actor congelado (por defecto {WARMUP} con --finetune, 0 si no)")
    ap.add_argument("--finetune", help="checkpoint .pt del que se toma solo el actor; el critico se entrena solo las primeras 100 iteraciones")
    ap.add_argument("--tilt", choices=tuple(pi.IMU_SIZES), default="vector", help="entrada de inclinacion de la red")
    ap.add_argument("--recompensa", choices=("clasica", "pid"), default="clasica",
                    help="pid: r = KP*P(dts) + KI*I(dts) + KD*D(dts) (ver ML/env.py); entrene desde cero, sin --finetune")
    args = ap.parse_args()
    assert not (args.recompensa == "pid" and args.finetune), "la recompensa pid se entrena desde cero"
    out = RUNS / args.name
    out.mkdir(parents=True, exist_ok=True)
    CONFIG["algorithm"]["symmetry_cfg"].update(use_mirror_loss=args.espejo > 0, mirror_loss_coeff=args.espejo)
    env, runner = make(args.envs, args.seed, args.tilt, args.recompensa)
    if args.resume:
        runner.load(str(out / "last.pt"), map_location=DEVICE)
    if args.finetune:                                          # el critico viejo no sirve: otra recompensa y otras entradas
        runner.load(args.finetune, load_cfg={"actor": True}, map_location=DEVICE)
    warmup = WARMUP if args.warmup is None and args.finetune else args.warmup or 0
    runner.alg.get_policy().requires_grad_(not warmup)
    first = -1 if runner.current_learning_iteration is None else runner.current_learning_iteration
    log = csv.writer(open(os.devnull if RANK else out / "log.csv", "a" if args.resume else "w", newline=""), lineterminator="\n")
    log.writerow(["iteracion", "minutos", "recompensa", "caidas_por_min", "validacion", "std", "lr", *env.env.weights])
    levels = csv.writer(open(os.devnull if RANK else out / "calidad.csv", "a" if args.resume else "w", newline=""), lineterminator="\n")
    levels.writerow(["iteracion", *env.env.slots])
    start, state = time.time(), dict(best=-1.0, valid=0.0, stale=0)

    def every(runner, it, losses, stats):
        env.level()
        if warmup and it - first == warmup:
            runner.alg.get_policy().requires_grad_(True)
        if RANK == 0:
            report(it)
        stop = torch.tensor(time.time() - start > args.hours * 3600 or 0 < args.iters <= it - first
                            or 0 < args.patience <= state["stale"]
                            or 0 < args.empeora < state["best"] - state["valid"], dtype=torch.int, device=DEVICE)
        if runner.is_distributed:                              # si uno para solo, el otro se queda esperandolo
            torch.distributed.broadcast(stop, src=0)
        if stop:
            raise TimeUp

    def report(it):
        if it % 100 == 99:
            export(runner, out / "last.npz", args.tilt)
            runner.save(str(out / "last.pt"))
            state["valid"] = validate(out / "last.npz")
            if state["valid"] > state["best"] + 0.003:              # menos que eso es ruido de validacion
                state["best"], state["stale"] = state["valid"], 0
                export(runner, out / "best.npz", args.tilt)
            else:
                state["stale"] += 1
        t = env.totals
        if it % 20 == 0 or it % 100 == 99:
            steps = max(t["steps"], 1)
            falls = t["falls"] / (env.num_envs * steps * pi.DT / 60)
            std = float(runner.alg.get_policy().distribution.std_param.detach().mean())
            minutes = (time.time() - start) / 60
            log.writerow([it, f"{minutes:.1f}", f"{t['reward'] / steps:.3f}", f"{falls:.1f}", f"{state['valid']:.3f}", f"{std:.3f}",
                          f"{runner.alg.learning_rate:.1e}", *[f"{t[k] / steps:.3f}" for k in env.env.weights]])
            print(f"it {it:5} {minutes:6.1f} min  recompensa {t['reward'] / steps:6.3f}  caidas/min {falls:5.1f}  "
                  f"de pie {state['valid']:.1%} (mejor {max(state['best'], 0):.1%})  std {std:.2f}", flush=True)
            levels.writerow([it, *env.quality.round(3)])
            worst = np.argsort(env.quality)[:6]
            print(f"         calidad media {env.quality.mean():.2f}, desigualdad {env.quality.std():.3f}, peores: " +
                  "  ".join(f"{env.env.slots[k]} {env.quality[k]:.2f}" for k in worst), flush=True)
            t.update(reward=0.0, falls=0.0, steps=0, **{k: 0.0 for k in env.env.weights})

    if (args.resume or args.finetune) and not RANK:            # sin esto la primera validacion reemplaza a la red de partida
        export(runner, out / "best.npz", args.tilt)
        state["best"] = state["valid"] = validate(out / "best.npz")
        print(f"red de partida: de pie {state['best']:.1%}", flush=True)
    runner.iteration_callbacks.append(every)
    try:
        runner.learn(10 ** 9)
    except TimeUp:
        pass
    if RANK:
        return
    export(runner, out / "last.npz", args.tilt)
    runner.save(str(out / "last.pt"))
    if not (out / "best.npz").exists():
        export(runner, out / "best.npz", args.tilt)
    (ROOT / "src" / "pi" / "policy.npz").write_bytes((out / "best.npz").read_bytes())


if __name__ == "__main__":
    main()
