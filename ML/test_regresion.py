"""Regresion exacta: guarda o compara las salidas del simulador, la red, el PD, el modelo y la cara.

    python ML/test_regresion.py --guardar   antes de tocar el codigo
    python ML/test_regresion.py             despues: falla si cambia un solo numero
"""
import hashlib
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ML"))
from evaluate import IDEAL, PD_FILE, nothing, pd, pi, run  # noqa: E402

FILE = ROOT / "ML" / "regresion.npz"


def outputs():
    out = {}
    net = pi.Network(ROOT / "src" / "pi" / "policy.npz")
    for name, ctrl in (("fija", nothing), ("pd", pd(np.load(PD_FILE))), ("red", net)):
        ok, extra = run(ctrl, ["12", "26", "4E", "51"], 4, seed=7)
        out[name] = ok
        out[name + "_extra"] = np.array(list(extra.values()))
        out[name + "_ideal"] = run(ctrl, ["28", "46"], 1, IDEAL)[0]
    x = np.random.default_rng(0).normal(size=(16, pi.OBS_SIZE)) * 3
    out["red_salida"] = net(x)
    xml = (ROOT / "src" / "sim" / "plen2.xml").read_bytes()
    subprocess.run([sys.executable, str(ROOT / "src" / "sim" / "build_model.py")], check=True, capture_output=True)
    out["xml_igual"] = np.array(xml == (ROOT / "src" / "sim" / "plen2.xml").read_bytes())
    sys.path.insert(0, str(ROOT / "src" / "pi"))
    import face
    frames = np.stack([face.draw(m, g) for m in face.MOODS for g in ((0, 0), (0.7, -0.4))])
    out["cara"] = np.frombuffer(hashlib.sha256(frames.tobytes()).digest(), np.uint8)
    return out


if __name__ == "__main__":
    now = outputs()
    if "--guardar" in sys.argv:
        np.savez(FILE, **now)
        print("guardado", FILE.name, {k: v.shape for k, v in now.items()})
    else:
        old = dict(np.load(FILE))
        assert now.keys() == old.keys()
        bad = [k for k in now if not np.array_equal(now[k], old[k])]
        assert not bad, f"cambio en: {bad}"
        assert now["xml_igual"], "build_model.py ya no genera el mismo plen2.xml"
        print("regresion exacta: todo igual")
