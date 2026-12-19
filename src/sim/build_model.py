"""Ensambla los STL de PLEN2 (cabeza OLED y piezas para MG90S) en plen2.xml para MuJoCo.

pip install mujoco numpy trimesh manifold3d

Posiciones: medidas en los agujeros y pivotes de los propios STL. Sentido de giro y postura inicial: los del
editor de movimientos oficial (plen-MotionEditor_Web). Robot: x = adelante, y = izquierda, z = arriba; mm y gramos.
"""
import importlib.util
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).parent
ASSETS = HERE.parents[1] / "assets"            # piezas STL


def module(folder):
    spec = importlib.util.spec_from_file_location(folder.replace("-", "_"), ASSETS / folder / "build.py")
    made = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(made)
    return made


backpack = module("stl-mochila")
mg90s = backpack.mg90s
A, H, R, W = mg90s.A, mg90s.H, mg90s.R, mg90s.W                # cuanto crecio cada hueco

# --- Servo: MG90S a 4.8 V ---
TORQUE = 1.8 * 0.0981          # N m (1.8 kg cm)
SPEED = np.radians(60) / 0.10  # rad/s (0.10 s/60 grados)
SERVO_G = 13.4

# --- Masas estimadas: PESE SU ROBOT y ajuste ---
PLASTIC = 1.1e-3               # g/mm3: PLA casi macizo, porque las paredes son finas
SHIELD_G, BATTERY_G, PI_G = 35, 109, 70   # shield FNK0050, portapilas con 2 x 18650, Pi 5 con disipador
OLED_G = 5

# --- Ejes, en mm ---
SH = np.array([0, 32.6 + H, -(27.2 - backpack.TORSO_TOP)])     # hombro: servo con el eje hacia el lado
HIP = np.array([0, 20.8 + H, -(74.6 + H - backpack.TORSO_TOP)])  # cadera: servo con el eje hacia abajo
TIP = 15.7 + H / 2             # punta del pivote delantero de brazos y cadera
ROLL = SH + [0, 13.6 + R, -5.5]
ELBOW = ROLL - [0, 0, 36.7]
THIGH = HIP + [0, -5, -14.6 - R]
PITCH = np.array([TIP - 8.5, THIGH[1] - 8.5, THIGH[2] - 11.6 - 2 * W])   # y = punta del pivote interior
KNEE = PITCH + [-0.5, -0.9, -28 - W]
ANKLE = KNEE + [0, 0, -28.8]
FOOT = ANKLE + [8.5, 8.5, -11.6 - 2 * W]
TILT = np.arcsin(0.199)        # los brazos salen 11.5 grados hacia fuera en reposo


def rot(code):
    """'+z +x -y' -> matriz cuyas filas dicen que eje de la pieza apunta a x, y, z del robot."""
    R = np.zeros((3, 3))
    for row, c in enumerate(code.split()):
        R[row, "xyz".index(c[1])] = 1 if c[0] == "+" else -1
    assert np.linalg.det(R) > 0, code
    return R


def flip(p):
    return np.array(p, float) * [1, -1, 1]


# cuerpo: (padre, eje de giro para valores positivos, punto del eje). Lado izquierdo y derecho.
LINKS = {
    "shoulder_pitch": ("torso", "y", SH), "shoulder_roll": ("shoulder_pitch", "-x", ROLL),
    "elbow_roll": ("shoulder_roll", "x", ELBOW),
    "thigh_yaw": ("torso", "z", HIP), "thigh_roll": ("thigh_yaw", "-x", THIGH), "thigh_pitch": ("thigh_roll", "y", PITCH),
    "knee_pitch": ("thigh_pitch", "y", KNEE), "foot_pitch": ("knee_pitch", "-y", ANKLE), "foot_roll": ("foot_pitch", "x", FOOT),
}
# pieza, orientacion, punto de la pieza, punto del robot donde va
el = ELBOW[2]
PARTS = {
    "left_shoulder_pitch": [("servo_bracket_shoulder_left", "+x -y -z", (0, 4, 0), SH)],
    "right_shoulder_pitch": [("servo_bracket_shoulder_right", "+x +y +z", (0, 4, -23), flip(SH))],
    "left_shoulder_roll": [("arm", "+z -y +x", (42.3, 8.8, 27.3), (TIP, ROLL[1], ROLL[2]))],
    "right_shoulder_roll": [("arm", "+z -y +x", (42.3, 8.8, 27.3), (TIP, -ROLL[1], ROLL[2]))],
    "left_elbow_roll": [
        ("elbow_back", "+z +x +y", (7.41, 19.81, 3), (TIP - 29.4 - H, ELBOW[1], el)),
        ("elbow_front", "+z +x +y", (7.0, 19.81, 14.4), (TIP - 1.7, ELBOW[1], el)),
        ("hand", "-x +z +y", (0, 17.45, -.25), (TIP - 15.9 - H / 2, ELBOW[1], el - 12.66))],
    "right_elbow_roll": [
        ("elbow_back", "+z +x +y", (7.41, 19.81, 3), (TIP - 29.4 - H, -ELBOW[1], el)),
        ("elbow_front", "+z +x +y", (7.0, 19.81, 14.4), (TIP - 1.7, -ELBOW[1], el)),
        ("hand", "+x -z +y", (0, 17.45, -.25), (TIP - 15.9 - H / 2, -ELBOW[1], el - 12.66))],
    "left_thigh_yaw": [("servo_bracket_hip_left", "+x -z +y", (0, 4, 0), HIP)],
    "right_thigh_yaw": [("servo_bracket_hip_right", "+x -z +y", (0, 4, -23), flip(HIP))],
    "left_thigh_roll": [("servo_box_mirror", "+z +x +y", (8.5, 18.4, 28.2), (TIP, THIGH[1], THIGH[2]))],
    "right_thigh_roll": [("servo_box", "+z +x +y", (19.7, 18.4, 28.2), (TIP, -THIGH[1], THIGH[2]))],
    "left_thigh_pitch": [("knee_left", "+z +y -x", (0, -32.2, 0), PITCH)],
    "right_thigh_pitch": [("knee_right", "-z -y -x", (0, -32.2, 40), flip(PITCH))],
    "left_knee_pitch": [("shin", "-y -z +x", (14.4, 9.15, -2.75), KNEE)],
    "right_knee_pitch": [("shin", "-y +z -x", (-14.4, 9.15, -2.75), flip(KNEE))],
    "left_foot_pitch": [("servo_box", "+x -z +y", (19.7, 18.4, 28.2), ANKLE)],
    "right_foot_pitch": [("servo_box_mirror", "-x +z +y", (8.5, 18.4, 28.2), flip(ANKLE))],
    "left_foot_roll": [
        ("ankle_left_front", "-y +x +z", (3, 0.85, 13.6), FOOT),
        ("ankle_left_back", "+y +x -z", (3, -39.85, -11.4), FOOT - [29.4 + H, 0, 0]),
        ("foot_left", "-y +x +z", (27.4, -12.7, 0), (FOOT[0] + 1.07, FOOT[1], FOOT[2] - 13.6 - A + 2.5))],
    "right_foot_roll": [
        ("ankle_right_front", "+y -x +z", (3, 32, 13.6), flip(FOOT)),
        ("ankle_right_back", "-y -x -z", (3, -3, -11.4), flip(FOOT) - [29.4 + H, 0, 0]),
        ("foot_right", "-y +x +z", (-13.1, -12.7, 0), (FOOT[0] + 1.07, -FOOT[1], FOOT[2] - 13.6 - A + 2.5))],
}
TORSO = [("body", "+y -z -x", (backpack.TORSO_TOP, 26.57, 38.36), (0, 0, 0)),
         ("head", "-y +x +z", (19.8, 22.3, 58.9), (0, 0, 0)), ("chin", "-y +z -x", (18.2, 0, 19.5), (0, 0, 0)),
         ("chest", "-y +x +z", (32.74, 26.15, 32.23), (8.8 + W, 0, -27.3)),
         ("servo_spacer", "+y -z -x", (-15.7, .5, -27.3), (9.5, 0, -29.55)),
         *[(part, "+x +y +z", (0, 0, 0), (0, 0, 0)) for part in ("pack_base", "pack", "pack_flap", "strap")]]
OLED_HEAD = {"head", "chin"}                                   # estas dos salen de stl-oled/
BLACK = {"body", "servo_spacer", "elbow_back", "elbow_front", "shin"}


def volume(mesh_file):
    """Volumen de un STL binario (mm3)."""
    raw = mesh_file.read_bytes()
    tri = np.frombuffer(raw, np.dtype([("f", "<f4", 12), ("a", "<u2")]), offset=84)["f"].reshape(-1, 4, 3)[:, 1:]
    return abs(np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() / 6)


def quat(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).ravel())
    return q


def build():
    spec = mujoco.MjSpec()
    spec.modelname = "plen2_oled"
    spec.meshdir = str(ASSETS)
    spec.compiler.degree = False
    spec.option.timestep = 0.002
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10
    spec.stat.extent, spec.stat.center = 0.25, [0, 0, 0.1]
    spec.visual.headlight.ambient = [.35] * 3
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1280, 960

    world = spec.worldbody
    spec.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                     rgb1=[.82, .86, .9], rgb2=[.72, .77, .83], width=256, height=256)
    spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=[.55, .7, .88], rgb2=[.93, .95, .98], width=256, height=256)
    mat = spec.add_material(name="floor", texrepeat=[20, 20], texuniform=True)
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid"
    world.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, .05], material="floor",
                   friction=[.8, .005, .0001], contype=1, conaffinity=1)
    world.add_light(pos=[.3, -.3, 1], dir=[-.3, .3, -1], castshadow=True)

    def add_parts(body, origin, parts, prefix):
        for part, code, at, to in parts:
            mesh = f"oled_{part}" if part in OLED_HEAD else part
            folder = "stl-oled" if part in OLED_HEAD else "stl-mochila" if part in backpack.PARTS else "stl-mg90s"
            if spec.mesh(mesh) is None:
                spec.add_mesh(name=mesh, file=f"{folder}/{part}.stl", scale=[.001] * 3,
                              inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_CONVEX)
            turn = rot(code)
            place = np.array(to, float) - turn @ mg90s.moved(part, at)
            pos = (place - origin) / 1000
            foot = part.startswith("foot")
            rgba = ([.15, .16, .18, 1] if part in BLACK else [.2, .4, .7, 1] if part in ("pack", "pack_base") else
                    [.95, .55, .15, 1] if foot or part in ("chin", "pack_flap", "strap") else [.93, .94, .96, 1])
            # Choques: todo contra el suelo, y una pierna contra la otra. No hay choque brazo-cuerpo.
            leg = any(k in prefix for k in ("foot", "knee"))
            contype, conaff = (2, 5) if leg and prefix.startswith("left") else (4, 3) if leg else (0, 1)
            name = f"{prefix}/{part}"
            body.add_geom(name=name if spec.geom(name) is None else name + "_2", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh, pos=pos, quat=quat(turn),
                          mass=volume(ASSETS / folder / f"{part}.stl") * PLASTIC / 1000, rgba=rgba,
                          contype=contype, conaffinity=conaff, friction=[.8, .005, .0001], condim=4 if foot else 3)

            for i in range(len(mg90s.SERVOS.get(part, ()))):
                T = mg90s.servo_pose(part, i)
                center = place + turn @ (T @ [mg90s.LENGTH / 2 - mg90s.SHAFT_END, 0, mg90s.CASE_H / 2, 1])[:3]
                body.add_geom(name=f"{prefix}/servo{i}", type=mujoco.mjtGeom.mjGEOM_BOX, pos=(center - origin) / 1000,
                              quat=quat(turn @ T[:3, :3]), size=np.array([mg90s.LENGTH, mg90s.WIDTH, mg90s.CASE_H]) / 2000,
                              mass=SERVO_G / 1000, rgba=[.35, .15, .5, 1], contype=0, conaffinity=0)

    def add_block(body, origin, name, center, size, grams, rgba=(.1, .1, .12, 1)):
        body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, pos=(np.array(center, float) - origin) / 1000,
                      size=np.array(size, float) / 2000, mass=grams / 1000, rgba=rgba, contype=0, conaffinity=0)

    zero = np.zeros(3)
    torso = world.add_body(name="torso", pos=[0, 0, .181])
    torso.add_freejoint(name="root")
    add_parts(torso, zero, TORSO, "torso")
    for (name, shape), grams in zip(backpack.stack().items(), (BATTERY_G, SHIELD_G, PI_G)):
        add_block(torso, zero, name, shape.centroid, shape.extents, grams, (.1, .5, .25, 1))
    spec.add_mesh(name="strap_right", file="stl-mochila/strap.stl", scale=[.001, -.001, .001],
                  inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_CONVEX)
    torso.add_geom(name="torso/strap_right", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="strap_right", mass=.002,
                   rgba=[.95, .55, .15, 1], contype=0, conaffinity=0)
    # La OLED, inclinada 13 grados como en stl-oled/build.py; los ojos son solo un ejemplo de imagen.
    c, sn = np.cos(np.radians(13)), np.sin(np.radians(13))
    screen = quat([[c, 0, -sn], [0, 1, 0], [sn, 0, c]])
    for name, pos, size, grams, rgba in (
            ("oled", (10.8, 0, 17.7), (1.2, 27.3, 27.8), OLED_G, [.05, .2, .5, 1]),
            ("screen", (12.2, 0, 20.2), (.2, 21.7, 10.9), 0, [0, 0, .02, 1]),
            ("eye_l", (12.3, 5, 20.2), (.2, 5, 6.5), 0, [.2, .9, 1, 1]),
            ("eye_r", (12.3, -5, 20.2), (.2, 5, 6.5), 0, [.2, .9, 1, 1])):
        torso.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, pos=np.array(pos) / 1000, quat=screen,
                       size=np.array(size) / 2000, mass=grams / 1000, rgba=rgba, contype=0, conaffinity=0)
    torso.add_site(name="imu", pos=np.array(backpack.IMU_POS) / 1000, quat=quat(np.array(backpack.IMU_AXES, float).T))
    for name, kind in (("gyro", mujoco.mjtSensor.mjSENS_GYRO), ("accel", mujoco.mjtSensor.mjSENS_ACCELEROMETER)):
        spec.add_sensor(name=name, type=kind, objtype=mujoco.mjtObj.mjOBJ_SITE, objname="imu")
    torso.add_camera(name="front", pos=[.36, -.18, .02], xyaxes=[.447, .894, 0, -.1, .05, 1],
                     mode=mujoco.mjtCamLight.mjCAMLIGHT_TRACKCOM)

    for s, side in ((1, "left"), (-1, "right")):
        bodies, origins = {"torso": torso}, {"torso": zero}
        for link, (parent, axis, at) in LINKS.items():
            name = f"{side}_{link}"
            at = at if s > 0 else flip(at)
            vec = np.zeros(3)
            vec["xyz".index(axis[-1])] = -1 if axis[0] == "-" else 1
            if axis[-1] == "y":                                 # los ejes laterales estan espejados
                vec = -vec * s
            home = {"shoulder_roll": s * TILT, "elbow_roll": -s * TILT}.get(link, 0)
            q = np.array([np.cos(home / 2), np.sin(home / 2), 0, 0])
            body = bodies[parent].add_body(name=name, pos=(at - origins[parent]) / 1000, quat=q)
            bodies[link], origins[link] = body, at
            body.add_joint(name=name, type=mujoco.mjtJoint.mjJNT_HINGE, axis=vec, armature=1e-4,
                           damping=TORQUE / SPEED)              # par-velocidad de un motor: sin carga llega a SPEED
            add_parts(body, at, PARTS[name], name)
            act = spec.add_actuator(name=name, target=name, trntype=mujoco.mjtTrn.mjTRN_JOINT)
            act.set_to_position(kp=3.0)
            act.forcelimited, act.forcerange = True, [-TORQUE, TORQUE]
    return spec


if __name__ == "__main__":
    spec = build()
    model = spec.compile()
    xml = spec.to_xml().replace(str(ASSETS), "../../assets")         # ruta relativa, para poder mover la carpeta
    (HERE / "plen2.xml").write_text(xml, encoding="utf-8")
    print(f"plen2.xml: {model.nu} servos, {model.body_mass.sum() * 1000:.0f} g")
