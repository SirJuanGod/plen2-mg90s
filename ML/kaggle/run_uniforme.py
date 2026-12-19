"""Ablacion del curriculo (todo uniforme). Se ejecuta en Kaggle (GPU T4): instala MuJoCo Warp y rsl_rl, entrena y evalua. Lo sube kaggle/launch.py; no hace falta tocarlo."""
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

HOURS, BENCH, SHA = 1.5, False, "b1bea25d582b4b892adfd3e21be8118a6e79ee9c38a60008f495e10838d81b1f"                             # kaggle/launch.py sustituye esta linea
work = Path("/kaggle/working/PLEN2")
code = next(Path("/kaggle/input").rglob("PLEN2.bin"))
assert hashlib.sha256(code.read_bytes()).hexdigest() == SHA, "Kaggle monto una version vieja del proyecto: vuelva a lanzar"
shutil.unpack_archive(code, work, "zip")
# Ablacion: sin reparto enfocado, las dos GPU practican todas las coreografias por igual
train = work / "ML" / "train.py"
old = "e.focus[:] = RANK % 2 == 1 if WORLD > 1 else np.arange(n) % 2 == 1"
assert old in train.read_text()
train.write_text(train.read_text().replace(old, "e.focus[:] = False"))
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "mujoco>=4.1", "trimesh", "manifold3d", "shapely", "scipy", "networkx", "mujoco-warp", "rsl-rl-lib"], check=True)
print("CPUs:", os.cpu_count(), flush=True)
run = lambda *a: subprocess.run([sys.executable, "-u", *a], cwd=work, check=True)
run("src/sim/build_model.py")
on = lambda gpus, *a: ("-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={gpus}", *a)
if BENCH:
    for gpus, envs in ((1, 4096), (2, 4096), (2, 8192), (2, 16384), (2, 32768)):
        done = subprocess.run([sys.executable, "-u", *on(gpus, "ML/bench.py", "--envs", str(envs))], cwd=work)
        if done.returncode:
            print(f"BENCH {gpus} x {envs}: fallo", flush=True)  # sin memoria, por ejemplo
    shutil.rmtree(work)
    sys.exit()
run("ML/evaluate.py", "--check")
run(*on(2, "ML/train.py", "--hours", str(HOURS)))
with open("/kaggle/working/evaluacion.txt", "w") as out:
    subprocess.run([sys.executable, "-u", "ML/evaluate.py"], cwd=work, check=True, stdout=out)
print(open("/kaggle/working/evaluacion.txt").read())
for f in ("src/pi/policy.npz", "ML/runs/base/log.csv", "ML/runs/base/last.pt", "ML/runs/base/best.npz", "ML/runs/base/calidad.csv"):
    shutil.copy(work / f, "/kaggle/working/")
shutil.rmtree(work)                                            # solo quedan los resultados como salida

