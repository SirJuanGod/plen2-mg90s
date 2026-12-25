"""
    python ML/train.py --hours 1              guarda la mejor en src/pi/policy.npz
    python ML/train.py --hours 1 --resume     sigue desde ML/runs/<name>/last.pt
    python ML/train.py --hours 1 --desde red.npz   parte de una red exportada
    torchrun --standalone --nproc_per_node=2 ML/train.py --hours 1
"""
import argparse
import csv
import os
import time
from pathlib import Path

import numpy as np
import torch
from env import ROOT, WEIGHTS, Env, pi
from evaluate import TRAIN, validate
from rsl_rl.env import VecEnv
from rsl_rl.runners import OnPolicyRunner
from tensordict import TensorDict
from torch import nn

WARMUP = 30                                                    # iteraciones en que solo aprende el critico
RUNS = Path(__file__).parent / "runs"
RANK, WORLD = int(os.environ.get("LOCAL_RANK", "0")), int(os.environ.get("WORLD_SIZE", "1"))
DEVICE = f"cuda:{RANK}" if torch.cuda.is_available() else "cpu"


def mirror_tables(joints):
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
    fix, body = block(pi.CORRECTED), block(joints)
    plain = (body[0], np.ones(len(joints)))
    actor = join([vector, spin] * pi.HISTORY + [fix] * pi.HISTORY + [body] * len(pi.PREVIEW) + [vector])
    extra = join([vector, vector, spin, ([0, 1], [1, -1]), ([1, 0], [1, 1]), body, ([0, 1], [1, 1]), plain, plain,
                  ([0], [1]), vector, ([0], [1]), body, ([0], [1])])
    return actor, extra, fix


class PlenEnv(VecEnv):

    def __init__(self, n, seed):
        self.env = e = Env(n, TRAIN, seed=seed)
        self.num_envs, self.num_actions, self.device, self.cfg = n, len(pi.CORRECTED), DEVICE, {}
        self.max_episode_length = int(e.length.max())
        self.episode_length_buf = torch.zeros(n, dtype=torch.long, device=DEVICE)
        self.tables = [(torch.as_tensor(p, device=DEVICE), torch.as_tensor(s, dtype=torch.float32, device=DEVICE))
                       for p, s in mirror_tables(e.joints)]
        e.focus[:] = RANK % 2 == 1 if WORLD > 1 else np.arange(n) % 2 == 1
        self.quality = np.full(len(e.slots), 0.5)
        self.seen = np.zeros((2, len(e.slots)))
        self.posture = np.zeros((2, n))
        self.totals = dict(reward=0.0, falls=0.0, steps=0, **{k: 0.0 for k in WEIGHTS})
        e.step(np.zeros((n, self.num_actions)))

    def tensor(self, x):
        return torch.as_tensor(x, dtype=torch.float32, device=DEVICE)

    def get_observations(self):
        e = self.env
        return TensorDict({"policy": self.tensor(e.observe()), "privileged": self.tensor(e.privileged()).clamp(-10, 10)},
                          batch_size=[self.num_envs], device=DEVICE)

    def step(self, actions):
        e = self.env
        reward, fell, over = e.step(actions.cpu().numpy())
        ended = fell | over                                    # acabar la coreografia no es fracasar: rsl_rl lo estima
        self.posture += [e.terms["ghost"], np.ones(e.n)]
        done = np.where(fell, 0, self.posture[0] / self.posture[1])[ended]
        np.add.at(self.seen, (slice(None), e.k[ended]), [done, np.ones(len(done))])
        self.posture[:, ended] = 0
        e.reset(np.flatnonzero(ended))
        self.episode_length_buf += 1
        self.episode_length_buf[torch.as_tensor(ended, device=DEVICE)] = 0
        t = self.totals
        t["reward"], t["falls"], t["steps"] = t["reward"] + reward.mean() / 5, t["falls"] + fell.sum(), t["steps"] + 1
        for key, value in e.terms.items():
            t[key] += WEIGHTS[key] * float(np.nanmean(value))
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


CONFIG = {
    "num_steps_per_env": 24, "save_interval": 10 ** 9, "obs_groups": {"actor": ["policy"], "critic": ["policy", "privileged"]},
    "algorithm": {"class_name": "PPO", "num_learning_epochs": 4, "num_mini_batches": 4, "optimizer": "adamw", "clip_param": 0.2, "gamma": 0.985, "lam": 0.95,
                   "value_loss_coef": 1.0, "entropy_coef": 0.002, "learning_rate": 5e-4, "max_grad_norm": 1.0, "schedule": "adaptive",
                   "desired_kl": 0.012, "symmetry_cfg": {"use_data_augmentation": True, "data_augmentation_func": mirror}},
    "actor": {"class_name": "MLPModel", "hidden_dims": [256, 128], "activation": "elu", "obs_normalization": True,
               "distribution_cfg": {"class_name": "GaussianDistribution", "init_std": 0.2, "std_range": (0.03, 0.4)}},
    "critic": {"class_name": "MLPModel", "hidden_dims": [256, 256], "activation": "elu", "obs_normalization": True}}


def export(runner, path):
    actor = runner.alg.get_policy()
    norm = actor.obs_normalizer
    linear = [layer for layer in actor.mlp if isinstance(layer, nn.Linear)]
    relu = {"relu": True} if CONFIG["actor"]["activation"] == "relu" else {}
    np.savez(path, **relu, mean=norm.mean.cpu().numpy(), std=(norm.std + norm.eps).cpu().numpy(),
             **{f"w{i}": l.weight.detach().cpu().numpy() for i, l in enumerate(linear)},
             **{f"b{i}": l.bias.detach().cpu().numpy() for i, l in enumerate(linear)})


def load_actor(runner, path):
    data, actor = np.load(path), runner.alg.get_policy()
    norm, linear = actor.obs_normalizer, [layer for layer in actor.mlp if isinstance(layer, nn.Linear)]
    put = lambda to, x: to.copy_(torch.as_tensor(x, dtype=to.dtype, device=to.device).reshape(to.shape))
    with torch.no_grad():
        put(norm._mean, data["mean"])
        put(norm._std, data["std"] - norm.eps)
        put(norm._var, (data["std"] - norm.eps) ** 2)
        norm.count.fill_(10 ** 8)                              # ya vio muchos datos: que los nuevos no la muevan de golpe
        for i, layer in enumerate(linear):
            put(layer.weight, data[f"w{i}"])
            put(layer.bias, data[f"b{i}"])
        actor.distribution.std_param.fill_(0.15)               # cerca de la que tenia corrida_2gpu al terminar


def freeze_actor(alg, frozen):
    for p in alg.actor.parameters():
        p.requires_grad_(not frozen)
    alg.schedule, alg.learning_rate = ("fixed", 1e-3) if frozen else ("adaptive", 1e-4)
    for group in alg.optimizer.param_groups:
        group["lr"] = alg.learning_rate


class TimeUp(Exception):
    pass


def make(envs, seed):
    if DEVICE != "cpu":
        import warp as wp
        wp.set_device(DEVICE)
    torch.manual_seed(seed + 1000 * RANK)
    env = PlenEnv(envs, seed + 1000 * RANK)
    runner = OnPolicyRunner(env, CONFIG, log_dir=None, device=DEVICE)
    norm = runner.alg.get_policy().obs_normalizer
    norm.forward = lambda x, f=norm.forward: f(x).clamp(-5, 5)     # igual que pi.Network en la Raspberry
    return env, runner


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hours", type=float, default=1.0)
    ap.add_argument("--envs", type=int, default=512 if DEVICE == "cpu" else 4096, help="robots por GPU")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default="base")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--desde", help="red .npz de la que partir; el critico empieza de cero")
    ap.add_argument("--capas", type=lambda x: tuple(map(int, x.split(","))), help="neuronas por capa de una red nueva, p. ej. 512,256")
    ap.add_argument("--paciencia", type=int, default=0, help="para tras tantas validaciones sin mejorar (0: nunca)")
    ap.add_argument("--no-instalar", action="store_true", help="no escribe src/pi/policy.npz al terminar")
    ap.add_argument("--parejo", action="store_true", help="todos los robots practican todas las coreografias por igual, sin la mitad dedicada a las peores")
    ap.add_argument("--validar", type=int, default=100, help="iteraciones entre validaciones")
    args = ap.parse_args()
    out = RUNS / args.name
    out.mkdir(parents=True, exist_ok=True)
    source = out / "last.npz" if args.resume else args.desde
    if source and "relu" in np.load(source).files:
        CONFIG["actor"]["activation"] = CONFIG["critic"]["activation"] = "relu"
    if source:                                                 # la red de partida manda en el tamano
        data = np.load(source)
        CONFIG["actor"]["hidden_dims"] = [data[f"b{i}"].size for i in range(sum(k.startswith("b") for k in data.files) - 1)]
    elif args.capas:
        CONFIG["actor"]["hidden_dims"] = list(args.capas)
    if args.desde:                                             # afinado: menos exploracion para no olvidar lo aprendido
        CONFIG["algorithm"] |= {"entropy_coef": 0.0005, "desired_kl": 0.008}
    env, runner = make(args.envs, args.seed)
    if args.parejo:
        env.env.focus[:] = False
    if args.resume:
        runner.load(str(out / "last.pt"))
    elif args.desde:
        load_actor(runner, args.desde)
        freeze_actor(runner.alg, True)
    log = csv.writer(open(os.devnull if RANK else out / "log.csv", "a" if args.resume else "w", newline=""), lineterminator="\n")  # noqa: SIM115
    log.writerow(["iteracion", "minutos", "recompensa", "caidas_por_min", "validacion", "std", "lr", *WEIGHTS])
    levels = csv.writer(open(os.devnull if RANK else out / "calidad.csv", "a" if args.resume else "w", newline=""), lineterminator="\n")  # noqa: SIM115
    levels.writerow(["iteracion", *env.env.slots])
    start, state = time.time(), {"best": -1.0, "valid": 0.0, "stale": 0}

    if args.resume and RANK == 0 and (out / "best.npz").exists():
        state["best"] = validate(out / "best.npz")
    if args.desde and not args.resume and RANK == 0:           # la red de partida es la marca a superar
        export(runner, out / "best.npz")
        state["best"] = state["valid"] = validate(out / "best.npz")
        print(f"red de partida: nota {state['best']:.1%}", flush=True)

    def every(runner, it, losses, stats):
        env.level()
        if args.desde and not args.resume and it == WARMUP - 1:
            freeze_actor(runner.alg, False)
        if RANK == 0:
            report(it)
        stop = torch.tensor(time.time() - start > args.hours * 3600 or 0 < args.paciencia <= state["stale"], dtype=torch.int, device=DEVICE)
        if runner.is_distributed:                              # si uno para solo, el otro se queda esperandolo
            torch.distributed.broadcast(stop, src=0)
        if stop:
            raise TimeUp

    def report(it):
        checked = it % args.validar == args.validar - 1
        if checked:
            export(runner, out / "last.npz")
            runner.save(str(out / "last.pt"))
            state["valid"] = validate(out / "last.npz")
            state["stale"] = 0 if state["valid"] > state["best"] else state["stale"] + 1
            if state["valid"] > state["best"]:
                state["best"] = state["valid"]
                export(runner, out / "best.npz")
        t = env.totals
        if it % 20 == 0 or checked:
            steps = max(t["steps"], 1)
            falls = t["falls"] / (env.num_envs * steps * pi.DT / 60)
            std = float(runner.alg.get_policy().distribution.std_param.detach().mean())
            minutes = (time.time() - start) / 60
            log.writerow([it, f"{minutes:.1f}", f"{t['reward'] / steps:.3f}", f"{falls:.1f}", f"{state['valid']:.3f}", f"{std:.3f}",
                          f"{runner.alg.learning_rate:.1e}", *[f"{t[k] / steps:.3f}" for k in WEIGHTS]])
            print(f"it {it:5} {minutes:6.1f} min  recompensa {t['reward'] / steps:6.3f}  caidas/min {falls:5.1f}  "
                  f"nota {state['valid']:.1%} (mejor {max(state['best'], 0):.1%})  std {std:.2f}", flush=True)
            levels.writerow([it, *env.quality.round(3)])
            worst = np.argsort(env.quality)[:6]
            print(f"         calidad media {env.quality.mean():.2f}, desigualdad {env.quality.std():.3f}, peores: " +
                  "  ".join(f"{env.env.slots[k]} {env.quality[k]:.2f}" for k in worst), flush=True)
            t.update(reward=0.0, falls=0.0, steps=0, **{k: 0.0 for k in WEIGHTS})

    runner.iteration_callbacks.append(every)
    try:
        runner.learn(10 ** 9)
    except TimeUp:
        pass
    if RANK:
        return
    export(runner, out / "last.npz")
    runner.save(str(out / "last.pt"))
    if not (out / "best.npz").exists():
        export(runner, out / "best.npz")
    if state["stale"] >= args.paciencia > 0:
        print(f"parada temprana: {state['stale']} validaciones sin mejorar", flush=True)
    if args.no_instalar:
        return
    (ROOT / "src" / "pi" / "policy.npz").write_bytes((out / "best.npz").read_bytes())


if __name__ == "__main__":
    main()
