"""Fraccion de pie por coreografia, mismos 32 robots, para postura fija, PD y red. Guarda CSV."""
import sys, numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2] / "rl"))
from evaluate import run, pd, nothing, PD_FILE, TRAIN, HELD_OUT, IDEAL, pi
net = pi.Network(sys.argv[1])
slots = sorted(TRAIN + sorted(HELD_OUT))      # Env ordena las coreografias; las filas siguen ese orden
rows = {}
for name, c in (("fija", nothing), ("pd", pd(np.load(PD_FILE))), ("red", net)):
    rows[name] = run(c, slots, 32)[0].mean(1)
    rows[name + "_ideal"] = run(c, slots, 1, IDEAL)[0].mean(1)
    print(name, rows[name].mean(), flush=True)
with open(sys.argv[2], "w") as f:
    f.write("coreografia,conjunto," + ",".join(rows) + "\n")
    for i, s in enumerate(slots):
        f.write(f"{s},{'test' if s in HELD_OUT else 'train'}," + ",".join(f"{rows[k][i]:.4f}" for k in rows) + "\n")
