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
SKIP = shutil.ignore_patterns("__pycache__", "runs", "*.mp4", "*.png", "policy.npz", "trims.json", "kaggle_out",
                              "kaggle_prueba")

ap = argparse.ArgumentParser()
ap.add_argument("--hours", type=float, default=3.0)
ap.add_argument("--bench", action="store_true")
ap.add_argument("--train", default="", help='argumentos extra para train.py, p. ej. "--recompensa pid --tilt angles"')
ap.add_argument("--nombre", default="plen2-gpu", help="nombre del notebook de Kaggle")
ap.add_argument("--continuar", help="carpeta con last.pt (p. ej. ML/kaggle_out/plen2-pid-s1): se sigue entrenando con --resume")
ap.add_argument("--semillas", type=int, nargs="+", help="un notebook por semilla (<nombre>-s<k>, train.py --seed k) "
                "con el mismo dataset, para comparar recompensas con al menos 3 corridas por brazo")
args = ap.parse_args()
name = "plen2-velocidad" if args.bench else args.nombre
# La CLI de Kaggle falla en Windows con rutas absolutas ("C:/..."): siempre se le pasa "." desde la carpeta.
kaggle = lambda *a, cwd=None: subprocess.run(["kaggle", *a], check=True, capture_output=True, text=True, cwd=cwd).stdout
user = next(l.split(":")[-1].strip() for l in kaggle("config", "view").splitlines() if "username" in l)

with tempfile.TemporaryDirectory() as tmp:
    data, files = Path(tmp) / "data", Path(tmp) / "PLEN2"
    for f in FOLDERS:
        shutil.copytree(ROOT / f, files / f, ignore=SKIP)
    if args.continuar:                                         # run.py agrega --resume al ver ML/runs/base/last.pt
        base = files / "ML/runs/base"
        base.mkdir(parents=True)
        for f in ("last.pt", "log.csv", "calidad.csv"):
            shutil.copy(Path(args.continuar) / f, base / f)
    data.mkdir()
    # Kaggle rechaza sin avisar el dataset si lo descomprime; con extension .bin lo guarda tal cual
    Path(shutil.make_archive(str(data / "PLEN2"), "zip", files)).rename(data / "PLEN2.bin")
    meta = {"title": "plen2-proyecto", "id": f"{user}/plen2-proyecto", "licenses": [{"name": "CC0-1.0"}]}
    (data / "dataset-metadata.json").write_text(json.dumps(meta))
    exists = meta["id"] in kaggle("datasets", "list", "--mine", "-s", meta["title"])
    if exists:
        kaggle("datasets", "version", "-p", ".", "-m", "codigo nuevo", cwd=data)
    else:
        kaggle("datasets", "create", "-p", ".", cwd=data)
    print("dataset subido:", meta["id"])
    for _ in range(20):                                       # cada 30 s: Kaggle responde 429 si se consulta mas seguido
        if meta["id"] in kaggle("datasets", "list", "--mine", "-s", meta["title"]):
            break
        time.sleep(30)
    else:
        raise SystemExit("El dataset no termino de procesarse; vuelva a lanzar en unos minutos")

    sha = hashlib.sha256((data / "PLEN2.bin").read_bytes()).hexdigest()
    for seed in args.semillas or [None]:
        title = name if seed is None else f"{name}-s{seed}"
        train = args.train.split() + ([] if seed is None else ["--seed", str(seed)])
        kernel = Path(tmp) / title
        kernel.mkdir()
        line = 'HOURS, BENCH, SHA = 3.0, False, ""'
        code = Path(__file__).with_name("run.py").read_text(encoding="utf-8")
        assert line in code
        code = code.replace(line, f'HOURS, BENCH, SHA = {args.hours}, {args.bench}, "{sha}"')
        assert "TRAIN_ARGS = []" in code
        code = code.replace("TRAIN_ARGS = []", f"TRAIN_ARGS = {train!r}")
        (kernel / "run.py").write_text(code, encoding="utf-8")
        (kernel / "kernel-metadata.json").write_text(json.dumps({
            "id": f"{user}/{title}", "title": title, "code_file": "run.py", "language": "python",
            "kernel_type": "script", "is_private": "true", "enable_gpu": "true", "enable_internet": "true", "machine_shape": "NvidiaTeslaT4",
            "dataset_sources": [meta["id"]]}))
        print(kaggle("kernels", "push", "-p", ".", "--accelerator", "NvidiaTeslaT4", cwd=kernel))
