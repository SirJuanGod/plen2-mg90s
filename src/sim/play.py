"""Reproduce las coreografias de ../motions en MuJoCo, con fisica.

    python play.py                  lista las coreografias
    python play.py 26               abre el visor con la 26 (Twist Dance), en bucle
    python play.py 26 --video x.mp4 guarda un video (pip install imageio imageio-ffmpeg)
    python play.py --check          prueba todas y dice en cuales se cae
"""
import argparse
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "pi"))
from plen import STEP_MS, UNSAFE, motions, targets             # noqa: E402  (el mismo codigo que mueve el robot)

SETTLE = 0.6                   # s quieto al principio y al final


class Player:
    def __init__(self):
        self.model = mujoco.MjModel.from_xml_path(str(HERE / "plen2.xml"))
        self.data = mujoco.MjData(self.model)
        self.joints = [self.model.actuator(i).name for i in range(self.model.nu)]

    def run(self, path, on_step=lambda: True):
        """Reproduce una coreografia. on_step se llama en cada paso; si devuelve False, se detiene."""
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        if "Get_Up" in path.name:                              # estas empiezan tumbado
            lean = np.radians(45 if "Down" in path.name else -45)
            d.joint("root").qpos[:] = [0, 0, .06, np.cos(lean), 0, np.sin(lean), 0]
        goals = np.radians(targets(path, self.joints))
        start, tilt, error, saturated, steps = None, 0.0, 0.0, 0, 0
        end = SETTLE + len(goals) * STEP_MS / 1000 + SETTLE
        while d.time < end:
            i = np.clip(int((d.time - SETTLE) * 1000 / STEP_MS), 0, len(goals) - 1)
            d.ctrl[:] = goals[i]
            mujoco.mj_step(m, d)
            if d.time >= SETTLE:
                if start is None:
                    start = d.body("torso").xpos.copy()
                up = d.body("torso").xmat[8]
                tilt = max(tilt, np.degrees(np.arccos(np.clip(up, -1, 1))))
                error = max(error, np.degrees(np.abs(d.actuator_length - d.ctrl).max()))
                saturated += np.abs(d.actuator_force).max() > 0.99 * m.actuator_forcerange[0, 1]
                steps += 1
            if not on_step():
                break
        torso = d.body("torso")
        return dict(tilt=tilt, fell=torso.xmat[8] < 0.5, error=error, saturated=100 * saturated / max(steps, 1),
                    moved=(torso.xpos - start)[:2] * 1000 if start is not None else np.zeros(2), seconds=d.time)


def bump(player, path):
    """Cuanto se meten brazos o piernas en el pecho o la mochila (mm), moviendo solo las articulaciones."""
    m, d = player.model, player.data
    pack = [m.geom(f"torso/{n}").id for n in ("chest", "pack", "pack_base", "pack_flap")]
    joined = ("torso", "shoulder_pitch", "thigh_yaw")          # estos tocan el torso porque van unidos a el
    limbs = [g for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
             and not m.body(m.geom_bodyid[g]).name.endswith(joined)]
    address = [m.joint(j).qposadr[0] for j in player.joints]
    worst = 0
    for pose in np.radians(targets(path, player.joints))[::4]:
        mujoco.mj_resetData(m, d)
        d.qpos[address] = pose
        mujoco.mj_kinematics(m, d)
        worst = min([worst] + [mujoco.mj_geomDistance(m, d, g, p, .01, None) for g in limbs for p in pack])
    return -worst * 1000


def check(player):
    print(f"{'coreografia':28}{'s':>6}{'inclin.':>9}{'error':>8}{'par max':>9}{'avance':>9}{'lado':>7}")
    unsafe = set()
    for path in motions().values():
        hit = bump(player, path)
        r = player.run(path)
        assert np.isfinite(player.data.qpos).all(), path.name
        if r["fell"] or hit > 2:
            unsafe.add(path.name[:2])
        print(f"{path.stem:28}{r['seconds']:6.1f}{r['tilt']:8.0f}o{r['error']:7.0f}o{r['saturated']:8.0f}%"
              f"{r['moved'][0]:7.0f}mm{r['moved'][1]:5.0f}mm{'   SE CAE' if r['fell'] else ''}"
              f"{f'   golpea la mochila ({hit:.0f} mm)' if hit > 2 else ''}")
    print(f"\n{len(motions()) - len(unsafe)} de {len(motions())} terminan de pie y sin golpes")
    if unsafe != UNSAFE:
        print("Actualice UNSAFE en pi/plen.py:", " ".join(sorted(unsafe)))


def video(player, path, file):
    import imageio
    fps = 30
    with mujoco.Renderer(player.model, 720, 960) as renderer, imageio.get_writer(file, fps=fps) as out:
        def frame():
            if player.data.time * fps >= frame.n:
                renderer.update_scene(player.data, "front")
                out.append_data(renderer.render())
                frame.n += 1
            return True
        frame.n = 0
        player.run(path, frame)
    print("guardado", file)


def view(player, path):
    import mujoco.viewer
    with mujoco.viewer.launch_passive(player.model, player.data) as viewer:
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = .6, 205, -12
        viewer.cam.lookat[:] = [0, 0, .1]
        while viewer.is_running():
            begin = time.perf_counter()

            def sync():
                if player.data.time * 60 >= sync.n:
                    viewer.sync()
                    sync.n += 1
                    time.sleep(max(0, player.data.time - (time.perf_counter() - begin)))
                return viewer.is_running()
            sync.n = 0
            player.run(path, sync)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("slot", nargs="?", help="numero de la coreografia, p. ej. 26")
    ap.add_argument("--video", metavar="ARCHIVO")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if args.check:
        check(Player())
    elif not args.slot:
        print("\n".join(f.stem for f in motions().values()))
    elif args.slot.upper() not in motions():
        ap.error(f"no existe la coreografia {args.slot}")
    else:
        path = motions()[args.slot.upper()]
        video(Player(), path, args.video) if args.video else view(Player(), path)
