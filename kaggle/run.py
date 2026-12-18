"""Se ejecuta en Kaggle (GPU T4): instala MuJoCo Warp y rsl_rl, entrena y evalua. Lo sube kaggle/launch.py; no hace falta tocarlo."""
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

HOURS, BENCH, SHA = 3.0, False, ""                             # kaggle/launch.py sustituye esta linea
work = Path("/kaggle/working/PLEN2")
code = next(Path("/kaggle/input").rglob("PLEN2.bin"))
assert hashlib.sha256(code.read_bytes()).hexdigest() == SHA, "Kaggle monto una version vieja del proyecto: vuelva a lanzar"
shutil.unpack_archive(code, work, "zip")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "mujoco>=4.1", "trimesh", "manifold3d", "shapely", "scipy", "networkx", "mujoco-warp", "rsl-rl-lib"], check=True)
print("CPUs:", os.cpu_count(), flush=True)
run = lambda *a: subprocess.run([sys.executable, "-u", *a], cwd=work, check=True)
run("sim/build_model.py")
on = lambda gpus, *a: ("-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={gpus}", *a)
if BENCH:
    for gpus, envs in ((1, 4096), (2, 4096), (2, 8192), (2, 16384), (2, 32768)):
        done = subprocess.run([sys.executable, "-u", *on(gpus, "rl/bench.py", "--envs", str(envs))], cwd=work)
        if done.returncode:
            print(f"BENCH {gpus} x {envs}: fallo", flush=True)  # sin memoria, por ejemplo
    shutil.rmtree(work)
    sys.exit()
run("rl/evaluate.py", "--check")
run(*on(2, "rl/train.py", "--hours", str(HOURS)))
with open("/kaggle/working/evaluacion.txt", "w") as out:
    subprocess.run([sys.executable, "-u", "rl/evaluate.py"], cwd=work, check=True, stdout=out)
print(open("/kaggle/working/evaluacion.txt").read())
for f in ("pi/policy.npz", "rl/runs/base/log.csv", "rl/runs/base/last.pt", "rl/runs/base/best.npz", "rl/runs/base/calidad.csv"):
    shutil.copy(work / f, "/kaggle/working/")
shutil.rmtree(work)                                            # solo quedan los resultados como salida
