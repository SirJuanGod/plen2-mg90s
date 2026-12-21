"""Video de los dos robots, piezas originales y aligeradas, bailando la misma coreografia con una camara que da 360 grados.

    python diseno/video_robots.py 26 --salida diseno/resultados/robots_360.mp4

El robot aligerado usa las STL de assets/stl-new/ y la masa de cada pieza escalada por su volumen nuevo, asi la
simulacion tambien ve el robot mas liviano. Mismo codigo de movimiento que src/sim/play.py.
"""
import argparse
import os
import re
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import imageio                                                 # noqa: E402
import mujoco                                                  # noqa: E402
import numpy as np                                             # noqa: E402
import trimesh                                                 # noqa: E402
from PIL import Image, ImageDraw                               # noqa: E402

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src" / "sim"))
import play                                                    # noqa: E402

XML = ROOT / "src" / "sim" / "plen2.xml"
ASSETS = ROOT / "assets"
FPS, SIZE = 30, 640


def model_xml(lightened):
    """plen2.xml con rutas absolutas; si lightened, las STL nuevas y la masa de cada pieza por su volumen."""
    xml = XML.read_text()
    files = dict(re.findall(r'<mesh name="([^"]+)"[^>]*file="([^"]+)"', xml))
    base = ASSETS / "stl-new" if lightened else ASSETS
    xml = xml.replace('meshdir="../../assets"', f'meshdir="{base}"')
    if lightened:
        for name, f in files.items():
            ratio = trimesh.load(base / f).volume / trimesh.load(ASSETS / f).volume
            assert 0 < ratio <= 1 + 1e-6, (f, ratio)
            xml = re.sub(rf'(<geom [^>]*mass=")([0-9.e-]+)("[^>]*mesh="{re.escape(name)}")',
                         lambda g: f"{g[1]}{float(g[2]) * ratio:.7g}{g[3]}", xml)
    return xml


def record(lightened, path, total):
    """Cuadros del robot y lo que mide play.Player.run; la camara gira 360 grados en 'total' segundos."""
    p = play.Player()
    p.model = mujoco.MjModel.from_xml_string(model_xml(lightened))
    p.data = mujoco.MjData(p.model)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.elevation, cam.distance = -15, 0.6
    frames = []
    with mujoco.Renderer(p.model, SIZE, SIZE) as r:
        def frame():
            if p.data.time * FPS >= len(frames):
                cam.lookat[:] = p.data.body("torso").xpos
                cam.azimuth = 90 + 360 * p.data.time / total
                r.update_scene(p.data, cam)
                frames.append(r.render())
            return True
        result = p.run(path, frame)
    mass = p.model.body_subtreemass[p.model.body("torso").id] * 1000
    return frames, result, mass


def label(img, text, sub):
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    d.text((12, 10), text, fill=(0, 0, 0), font_size=26)
    d.text((12, 42), sub, fill=(60, 60, 60), font_size=18)
    return np.asarray(im)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("slot", help="numero de la coreografia, p. ej. 26 (python src/sim/play.py las lista)")
    ap.add_argument("--salida", type=Path, required=True)
    args = ap.parse_args()
    path = play.motions()[args.slot]
    total = play.SETTLE + len(play.targets(path, play.Player().joints)) * play.STEP_MS / 1000 + play.SETTLE
    runs = [record(k, path, total) for k in (False, True)]
    n = min(len(r[0]) for r in runs)
    with imageio.get_writer(args.salida, fps=FPS, quality=8) as out:
        for i in range(n):
            out.append_data(np.concatenate([
                label(f[i], title, f"{mass:.0f} g  {'se cae' if res['fell'] else 'de pie'}")
                for (f, res, mass), title in zip(runs, ("Original", "Aligerado"))], 1))
    for (_, res, mass), title in zip(runs, ("original", "aligerado")):
        print(f"{title}: {mass:.1f} g, inclinacion max {res['tilt']:.1f} grados, se cae: {bool(res['fell'])}")
    print("guardado", args.salida)


if __name__ == "__main__":
    main()
