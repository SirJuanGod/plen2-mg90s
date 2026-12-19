"""
python play.py                  lista las coreografias
python play.py 26               visor con la 26, en bucle
python play.py 26 --video x.mp4 guarda un video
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
import policy as pi                                            # noqa: E402
from plen import STEP_MS, UNSAFE, motions, targets             # noqa: E402  (el mismo codigo que mueve el robot)

SETTLE = 0.6


class Player:
    def __init__(self):
        self.model = mujoco.MjModel.from_xml_path(str(HERE / "plen2.xml"))
        self.data = mujoco.MjData(self.model)
        self.joints = [self.model.actuator(i).name for i in range(self.model.nu)]
        self.tilt = pi.Tilt(1)

    def imu(self):
        """Giroscopio y acelerometro del sitio imu, en ejes del robot, como en ML/env.py sin ruido."""
        d = self.data
        gyro, accel = np.clip(d.sensor("gyro").data, -8.7, 8.7), np.clip(d.sensor("accel").data, -39, 39)
        return gyro @ pi.SENSOR_TO_ROBOT.T, accel @ pi.SENSOR_TO_ROBOT.T

    def up(self):
        """Arriba estimado por el filtro, llevado a ejes del mundo."""
        return self.data.body("torso").xmat.reshape(3, 3) @ self.tilt.up[0]

    def run(self, path, on_step=lambda: True):
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        if "Get_Up" in path.name:
            lean = np.radians(45 if "Down" in path.name else -45)
            d.joint("root").qpos[:] = [0, 0, .06, np.cos(lean), 0, np.sin(lean), 0]
        goals = np.radians(targets(path, self.joints))
        mujoco.mj_forward(m, d)
        self.tilt.reset([0], d.body("torso").xmat.reshape(3, 3)[2][None] * pi.G)   # como ML/env.py: al empezar cae
        next_imu = 0.0
        start, tilt, error, saturated, steps = None, 0.0, 0.0, 0, 0
        end = SETTLE + len(goals) * STEP_MS / 1000 + SETTLE
        while d.time < end:
            i = np.clip(int((d.time - SETTLE) * 1000 / STEP_MS), 0, len(goals) - 1)
            d.ctrl[:] = goals[i]
            mujoco.mj_step(m, d)
            if d.time >= next_imu:
                gyro, accel = self.imu()
                self.tilt.update(gyro[None], accel[None])
                next_imu += pi.DT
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


def arrows(player, scene):
    """Flecha roja: eje Z del MPU6050 montado. Flecha verde: arriba tras la conversion de ejes y el filtro."""
    site = player.data.site("imu")
    for direction, rgba in ((site.xmat.reshape(3, 3)[:, 2], (1, .15, .1, 1)), (player.up(), (.1, .85, .2, 1))):
        if scene.ngeom >= scene.maxgeom:
            return
        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.zeros(9), np.array(rgba, np.float32))
        mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_ARROW, .007, site.xpos, site.xpos + .2 * direction)
        scene.ngeom += 1


def bump(player, path):
    m, d = player.model, player.data
    pack = [m.geom(f"torso/{n}").id for n in ("chest", "pack", "pack_base", "pack_flap")]
    joined = ("torso", "shoulder_pitch", "thigh_yaw")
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
        else:
            assert player.up()[2] > np.cos(np.radians(10)), f"{path.name}: el filtro del IMU no encuentra la vertical"
        print(f"{path.stem:28}{r['seconds']:6.1f}{r['tilt']:8.0f}o{r['error']:7.0f}o{r['saturated']:8.0f}%"
              f"{r['moved'][0]:7.0f}mm{r['moved'][1]:5.0f}mm{'   SE CAE' if r['fell'] else ''}"
              f"{f'   golpea la mochila ({hit:.0f} mm)' if hit > 2 else ''}")
    print(f"\n{len(motions()) - len(unsafe)} de {len(motions())} terminan de pie y sin golpes")
    if unsafe != UNSAFE:
        print("Actualice UNSAFE en pi/plen.py:", " ".join(sorted(unsafe)))


def video(player, path, file):
    import imageio
    fps = 30
    cam = mujoco.MjvCamera()
    cam.type, cam.trackbodyid = mujoco.mjtCamera.mjCAMERA_TRACKING, player.model.body("torso").id
    cam.distance, cam.azimuth, cam.elevation = .75, 140, -15
    with mujoco.Renderer(player.model, 720, 960) as renderer, imageio.get_writer(file, fps=fps) as out:
        def frame():
            if player.data.time * fps >= frame.n:
                renderer.update_scene(player.data, cam)
                arrows(player, renderer.scene)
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
                    viewer.user_scn.ngeom = 0
                    arrows(player, viewer.user_scn)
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
