"""Pasos por segundo del entrenamiento y que lo frena, para elegir cuantos robots por GPU. No guarda nada.

    torchrun --standalone --nproc_per_node=2 rl/bench.py --envs 8192
"""
import argparse
import subprocess
import time

import numpy as np
import torch

from train import CONFIG, DEVICE, RANK, make

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--envs", type=int, default=4096)
ap.add_argument("--iterations", type=int, default=4)
args = ap.parse_args()
env, runner = make(args.envs, 0)

spent = dict(entorno=0.0, fisica=0.0)                          # fisica: GPU y copias; el resto del entorno es numpy


def timed(owner, name, key):
    f = getattr(owner, name)

    def call(*a, **k):
        t = time.perf_counter()
        try:
            return f(*a, **k)
        finally:
            spent[key] += time.perf_counter() - t
    setattr(owner, name, call)


runner.learn(2)                                                # compila y reparte las caidas
timed(env, "step", "entorno")
if DEVICE != "cpu":                                            # mujoco.batch no deja sustituir sus metodos
    for name in ("step", "forward", "reset", "set_const"):
        timed(env.env.b, name, "fisica")
gpu = None
if RANK == 0 and DEVICE != "cpu":
    gpu = subprocess.Popen(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used", "--format=csv,noheader,nounits", "-l", "1"],
                           stdout=subprocess.PIPE, text=True)
start = time.perf_counter()
runner.learn(args.iterations)
total = time.perf_counter() - start
if RANK == 0:
    world = runner.gpu_world_size
    steps = args.iterations * CONFIG["num_steps_per_env"] * args.envs * world
    share = {"fisica": spent["fisica"], "numpy": spent["entorno"] - spent["fisica"], "red": total - spent["entorno"]}
    print(f"BENCH {world} proceso(s) x {args.envs} robots: {steps / total:8.0f} pasos/s, {total / args.iterations:5.1f} s/iteracion  " +
          "  ".join(f"{k} {v / total:.0%}" for k, v in share.items()), flush=True)
    if gpu:
        gpu.terminate()
        rows = np.array([[float(x) for x in line.split(",")] for line in gpu.communicate()[0].splitlines() if line.count(",") == 2])
        for i in np.unique(rows[:, 0]):
            use = rows[rows[:, 0] == i]
            print(f"BENCH    GPU {i:.0f}: uso medio {use[:, 1].mean():.0f} %, memoria {use[:, 2].max() / 1024:.1f} GiB", flush=True)
if runner.is_distributed:
    torch.distributed.destroy_process_group()
