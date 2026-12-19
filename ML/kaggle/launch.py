"""Sube el proyecto a Kaggle como dataset privado y lanza el entrenamiento (necesita la CLI de kaggle con sesion).

    python ML/kaggle/launch.py --hours 3     sube y entrena en dos GPU T4 (Kaggle da 30 h de GPU por semana)
    python ML/kaggle/launch.py --bench       solo mide la velocidad con 1 y 2 GPU y distintos numeros de robots
    kaggle kernels logs -f <usuario>/plen2-gpu       registro en vivo
    kaggle kernels output <usuario>/plen2-gpu -p ML/kaggle_out   descarga los resultados
"""
import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FOLDERS = ["src/motions", "src/pi", "src/sim", "ML", "assets/stl", "assets/stl-mg90s", "assets/stl-mochila",
           "assets/stl-oled"]
SKIP = shutil.ignore_patterns("__pycache__", "runs", "*.mp4", "*.png", "plen2.xml", "policy.npz", "trims.json", "kaggle_out",
                              "kaggle_prueba")

ap = argparse.ArgumentParser()
ap.add_argument("--hours", type=float, default=3.0)
ap.add_argument("--bench", action="store_true")
args = ap.parse_args()
name = "plen2-velocidad" if args.bench else "plen2-gpu"
# La CLI de Kaggle falla en Windows con rutas absolutas ("C:/..."): siempre se le pasa "." desde la carpeta.
kaggle = lambda *a, cwd=None: subprocess.run(["kaggle", *a], check=True, capture_output=True, text=True, cwd=cwd).stdout
user = next(l.split(":")[-1].strip() for l in kaggle("config", "view").splitlines() if "username" in l)

with tempfile.TemporaryDirectory() as tmp:
    data, files = Path(tmp) / "data", Path(tmp) / "PLEN2"
    for f in FOLDERS:
        shutil.copytree(ROOT / f, files / f, ignore=SKIP)
    data.mkdir()
    # Kaggle rechaza sin avisar el dataset si lo descomprime; con extension .bin lo guarda tal cual
    Path(shutil.make_archive(str(data / "PLEN2"), "zip", files)).rename(data / "PLEN2.bin")
    meta = {"title": "plen2-proyecto", "id": f"{user}/plen2-proyecto", "licenses": [{"name": "CC0-1.0"}]}
    (data / "dataset-metadata.json").write_text(json.dumps(meta))
    exists = meta["id"] in kaggle("datasets", "list", "--mine", "-s", meta["title"])
    if exists:
        kaggle("datasets", "version", "-p", ".", "-m", "codigo nuevo", cwd=data)
    else:
        kaggle("datasets", "create", "-p", ".", cwd=data)     # privado por defecto
    print("dataset subido:", meta["id"])
    for _ in range(60):                                        # Kaggle tarda unos minutos en procesarlo
        if meta["id"] in kaggle("datasets", "list", "--mine", "-s", meta["title"]):
            break
        time.sleep(10)
    else:
        raise SystemExit("El dataset no termino de procesarse; vuelva a lanzar en unos minutos")

    kernel = Path(tmp) / "kernel"
    kernel.mkdir()
    line = 'HOURS, BENCH, SHA = 3.0, False, ""'
    code = Path(__file__).with_name("run.py").read_text(encoding="utf-8")
    assert line in code
    sha = hashlib.sha256((data / "PLEN2.bin").read_bytes()).hexdigest()
    code = code.replace(line, f'HOURS, BENCH, SHA = {args.hours}, {args.bench}, "{sha}"')
    (kernel / "run.py").write_text(code, encoding="utf-8")
    (kernel / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{user}/{name}", "title": name, "code_file": "run.py", "language": "python",
        "kernel_type": "script", "is_private": "true", "enable_gpu": "true", "enable_internet": "true", "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [meta["id"]]}))
    print(kaggle("kernels", "push", "-p", ".", "--accelerator", "NvidiaTeslaT4", cwd=kernel))
