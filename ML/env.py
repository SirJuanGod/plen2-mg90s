import os
import sys
from pathlib import Path
from typing import ClassVar

import mujoco
import numpy as np

try:
    from mujoco import batch
except ImportError:                                            # MuJoCo 3.17, el que usa NablaEngine (nabla.py)
    batch = None

ROOT = Path(__file__).parent.parent
sys.path[:0] = [str(ROOT / "src" / "pi")]
import plen
import policy as pi

STEP = 0.004
SUB = round(pi.DT / STEP)
HOLD = 0.6

EXCLUDED = {"58", "59", "17", "19", "1A", "1C", "2E", "30"}
if os.environ.get("PLEN_COREOGRAFIAS"):                        # otra carpeta de JSON, sin tocar src/motions
    FOLDER = {f.name[:2]: f for f in sorted(Path(os.environ["PLEN_COREOGRAFIAS"]).glob("*.json")) if "Empty" not in f.name}
    assert FOLDER, "PLEN_COREOGRAFIAS no tiene coreografias"
    plen.motions = lambda: FOLDER
    EXCLUDED = {"58", "59"}                                    # las otras chocaban consigo mismas; en la carpeta corregida ya no

RANDOM = {
    "speed": (3.0, 9.1), "torque": (0.75, 1.05), "lash": (0.026, 0.069), "delay": (0.040, 0.096), "stiffness": (2.0, 4.5),
    "zero": np.radians(2.0),
    "mass": (0.9, 1.12), "com": 0.006, "friction": (0.45, 1.1),
    "mount": np.radians(3.0), "gyro_bias": 0.03, "gyro_noise": 0.06, "accel_noise": 0.5, "accel_bias": 0.3, "push": 0.12,
    "armature": (0.5, 3.0),
    "links": 0.10,
    "floor": (0.008, 0.03),
    "supply": (0.05, 0.25), "current": (3.0, 8.0), "load": (0.0, 1.0),
    "pwm": True}
IDEAL = {
    "speed": (10.47, 10.47), "torque": (1, 1), "lash": (0, 0), "delay": (0, 0), "stiffness": (3, 3), "zero": 0, "mass": (1, 1), "com": 0,
    "friction": (0.8, 0.8), "mount": 0, "gyro_bias": 0, "gyro_noise": 0, "accel_noise": 0, "accel_bias": 0, "push": 0,
    "armature": (1, 1), "links": 0, "floor": (0.02, 0.02), "supply": (0, 0), "current": (1e9, 1e9), "load": (0, 0), "pwm": False}
VOLT, STALL = 5.0, 0.75
PWM = np.radians(20000 / 4096 / plen.US_PER_DEG)

# Manda el fantasma (ghost, legs, pace: 10 de 11.2). El resto solo desempata: como lo consiga la red es cosa suya.
WEIGHTS = {"ghost": 6.0, "legs": 2.0, "pace": 2.0, "posture": 0.3, "balance": 0.3, "steady": 0.1, "height": 0.1, "stepping": 0.3, "style": 0.1,
           "jerk": -0.15, "slip": -0.3, "effort": -0.1, "impact": -0.1, "feet": -2.0}
FALL = -12.0
# Fantasma: el mismo robot haciendo la coreografia perfecta. Se comparan estos puntos, vistos desde el pie de apoyo del fantasma.
GHOST = ("torso", "torso", "left_elbow_roll", "right_elbow_roll", "left_knee_pitch", "right_knee_pitch")     # y las dos suelas
HEAD = 0.05                                                    # el segundo punto del torso, mas arriba: mide la inclinacion
SCALES = (0.4, 0.006), (0.4, 0.015), (0.2, 0.05)               # peso y metros: precision final, media y atraccion desde lejos

LATE = 7                                                       # pasos (140 ms): lo que tardan los servos en llegar. El fantasma espera eso;
                                                               # si no, a la red le conviene encoger el movimiento para "llegar a tiempo"
PACE = 0.3                                                     # rad/s: lo mismo para la velocidad de las piernas ("pace")
TRUE = np.radians(3.0)                                         # error de los angulos de las piernas con el que "legs" baja a 1/e
APART = 0.004                                                  # metros: por debajo de esta separacion entre suelas se castiga


def outline(model, sides=16):
    """Contorno convexo de cada pie en el marco de su suela: normales y alcance de sus lados, puntos extremos y grosor."""
    angle = np.arange(sides) * 2 * np.pi / sides
    normal, reach, corners, tall = np.stack([np.cos(angle), np.sin(angle)], -1), [], [], []
    for side in ("left", "right"):
        g, R = model.geom(f"{side}_foot_roll/foot_{side}"), np.zeros(9)
        mesh = model.mesh(g.dataid[0])
        mujoco.mju_quat2Mat(R, g.quat)
        points = model.mesh_vert[mesh.vertadr[0]:mesh.vertadr[0] + mesh.vertnum[0]] @ R.reshape(3, 3).T + g.pos - model.site(f"{side}_sole").pos
        far = points[:, :2] @ normal.T
        rim, top = points[far.argmax(0), :2], points[:, 2].max()
        reach.append(far.max(0))
        tall.append(top)
        corners.append(np.vstack([np.c_[rim, np.full(sides, z)] for z in (0, top / 2, top)]))
    return normal, np.array(reach), np.array(corners), np.array(tall)


def clearance(sole, turn, shape, lib=np):
    """Separacion entre los dos pies en metros; negativa si se atraviesan. Sirve con numpy y, derivable, con torch."""
    normal, reach, corners, tall = shape
    gaps = []
    for a, b in ((0, 1), (1, 0)):
        world = lib.einsum("...ij,pj->...pi", turn[..., b, :, :], corners[b]) + (sole[..., b, :] - sole[..., a, :])[..., None, :]
        local = lib.einsum("...ij,...pi->...pj", turn[..., a, :, :], world)
        beside = lib.amax(lib.einsum("...pj,kj->...pk", local[..., :2], normal) - reach[a], -1)
        above = lib.maximum(-local[..., 2], local[..., 2] - tall[a])
        gaps.append(lib.amin(lib.maximum(beside, above), -1))
    return lib.minimum(*gaps)


def ghost_score(error, lib=np):
    """Mitad el promedio de los puntos y mitad el peor: no vale clavar siete y descuidar uno."""
    each = sum(w * lib.exp(-(error / size) ** 2) for w, size in SCALES)
    return 0.5 * each.mean(-1) + 0.5 * lib.amin(each, -1)


def build():
    spec = mujoco.MjSpec.from_file(str(ROOT / "src" / "sim" / "plen2.xml"))
    spec.option.timestep = STEP
    spec.option.iterations = 8
    for geom in spec.geoms:
        foot = "/foot_" in (geom.name or "")
        if geom.name != "floor":
            geom.contype, geom.conaffinity = (1, 1) if foot else (0, 0)
    model = spec.compile()
    for side in ("left", "right"):
        body = spec.body(f"{side}_foot_roll")
        sole = spec.geom(f"{side}_foot_roll/foot_{side}")
        g = model.geom(sole.name)
        mesh, R = model.mesh(g.dataid[0]), np.zeros(9)
        mujoco.mju_quat2Mat(R, g.quat)
        points = model.mesh_vert[mesh.vertadr[0]:mesh.vertadr[0] + mesh.vertnum[0]] @ R.reshape(3, 3).T + g.pos
        low, high = points.min(0), points.max(0)
        body.add_site(name=f"{side}_sole", pos=[*(low + high)[:2] / 2, low[2]], quat=[1, 0, 0, 0])
        spec.add_sensor(name=f"{side}_force", type=mujoco.mjtSensor.mjSENS_CONTACT, objtype=mujoco.mjtObj.mjOBJ_GEOM,
                        objname=sole.name, reftype=mujoco.mjtObj.mjOBJ_GEOM, refname="floor", intprm=[1 << 1, 3, 1])
    return spec.compile()


def cuda():
    if os.environ.get("PLEN_FISICA") == "cpu":                 # GPU sin soporte para MuJoCo Warp (p. ej. Pascal)
        return False
    try:
        import warp as wp
        return wp.is_cuda_available()
    except ImportError:
        return False


def quat2mat(q):
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                     2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                     2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)


class WarpBatch:
    QUAT: ClassVar = {"xmat": "xquat", "site_xmat": "site_xquat"}
    PUSH = ("qpos", "qvel", "ctrl")
    FIELDS = ("dof_damping", "actuator_forcerange", "actuator_gainprm", "actuator_biasprm", "body_mass", "body_ipos",
              "geom_friction", "dof_armature", "body_inertia", "geom_solref")

    def __init__(self, m, nsim):
        import mujoco_warp as mjw
        import warp as wp
        wp.config.quiet = True
        self.wp, self.mjw, self.n = wp, mjw, nsim
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        self.m = mjw.put_model(m, batch_sizes={f: nsim for f in self.FIELDS})
        self.d = mjw.put_data(m, d, nworld=nsim, nconmax=16, njmax=96)
        self.m.opt.warn_overflow &= ~mjw.OverflowType.ITERATIONS
        self.host, self.fields, self.graph = {}, {}, None
        if wp.get_device().is_cuda:
            mjw.step(self.m, self.d)
            with wp.ScopedCapture() as capture:
                mjw.step(self.m, self.d)
            self.graph = capture.graph

    def _get(self, name):
        x = getattr(self.d, self.QUAT.get(name, name)).numpy()
        return quat2mat(x) if name in self.QUAT else x

    def _pull(self):
        for name, x in self.host.items():
            x[:] = self._get(name)

    def _push(self):
        for name in self.PUSH:
            if name in self.host:
                getattr(self.d, name).assign(self.host[name].astype(np.float32))
        if "actuator_forcerange" in self.fields:
            self.m.actuator_forcerange.assign(self.fields["actuator_forcerange"].astype(np.float32))

    def bind(self, name):
        return self.host.setdefault(name, self._get(name).astype(np.float64))

    def expand(self, field):
        return self.fields.setdefault(field, getattr(self.m, field).numpy().astype(np.float64))

    def set_const(self, ids=None):
        for field, x in self.fields.items():
            getattr(self.m, field).assign(x.astype(np.float32))
        self.mjw.set_const(self.m, self.d)

    def reset(self, ids, stage=None):
        mask = np.zeros(self.n, bool)
        mask[ids] = True
        self.mjw.reset_data(self.m, self.d, self.wp.array(mask))
        self._pull()

    def forward(self, ids=None):
        self._push()
        self.mjw.forward(self.m, self.d)
        self._pull()

    def step(self):
        self._push()
        if self.graph:
            self.wp.capture_launch(self.graph)
        else:
            self.mjw.step(self.m, self.d)
        self._pull()


def turn(axis_angle):
    x, y, z = np.moveaxis(axis_angle, -1, 0)
    o = np.zeros_like(x)
    return np.eye(3) + np.stack([np.stack([o, -z, y], -1), np.stack([z, o, -x], -1), np.stack([-y, x, o], -1)], -2)


def facing(points, ahead):
    """Gira en horizontal para que `ahead` (el frente del torso) quede sobre X: el fantasma no tiene rumbo propio."""
    c, s = np.moveaxis(ahead[..., :2] / np.linalg.norm(ahead[..., :2], axis=-1, keepdims=True).clip(1e-6), -1, 0)
    x, y, z = np.moveaxis(points, -1, 0)
    c, s = c[..., None], s[..., None]
    return np.stack([x * c + y * s, y * c - x * s, z], -1)


class Env:
    def __init__(self, n, slots, seed=0, realism=RANDOM, threads=None, random_start=True, warp=None):
        self.n, self.realism, self.rng, self.random_start = n, realism, np.random.default_rng(seed), random_start
        self.model = m = build()
        self.joints = [m.actuator(i).name for i in range(m.nu)]
        warp = cuda() if warp is None else warp
        self.b = WarpBatch(m, n) if warp else batch.Batch(m, nsim=n, **({"nthread": threads} if threads else {}))
        self.qadr = np.array([m.joint(j).qposadr[0] for j in self.joints])
        self.vadr = np.array([m.joint(j).dofadr[0] for j in self.joints])
        self.fix = np.array([self.joints.index(j) for j in pi.CORRECTED])
        self.torso = m.body("torso").id
        self.sole = [m.site(f"{s}_sole").id for s in ("left", "right")]
        self._points()
        self.shape = outline(m)
        self.weight = m.body_mass.sum() * pi.G
        self.top = m.actuator_forcerange[0, 1]

        self._choreographies(slots)

        b = self.b
        self.qpos, self.qvel, self.ctrl = b.bind("qpos"), b.bind("qvel"), b.bind("ctrl")
        self.xmat, self.xpos, self.com = b.bind("xmat"), b.bind("xpos"), b.bind("subtree_com")
        self.site, self.sitemat = b.bind("site_xpos"), b.bind("site_xmat")
        self.sensors, self.force = b.bind("sensordata"), b.bind("actuator_force")
        self.damping, self.limit = b.expand("dof_damping"), b.expand("actuator_forcerange")
        self.gain, self.bias = b.expand("actuator_gainprm"), b.expand("actuator_biasprm")
        self.mass, self.ipos = b.expand("body_mass"), b.expand("body_ipos")
        self.friction, self.solref = b.expand("geom_friction"), b.expand("geom_solref")
        self.armature, self.inertia = b.expand("dof_armature"), b.expand("body_inertia")
        self.floor = [m.geom("floor").id, *[m.geom(f"{s}_foot_roll/foot_{s}").id for s in ("left", "right")]]
        self.adr = {s: m.sensor(s).adr[0] for s in ("gyro", "accel", "left_force", "right_force")}

        self.tilt, self.eyes = pi.Tilt(n), pi.Observer(n)
        self.k, self.t = np.zeros(n, int), np.zeros(n, int)
        self.sent = np.zeros((n, 8, m.nu))
        self.volt = np.ones(n)
        self.robot = {}
        self.odds = np.full(len(self.slots), 1 / len(self.slots))
        self.focus = np.zeros(n, bool)
        self.prev = np.zeros((n, 2, len(self.fix)))
        self.last_sole = np.zeros((n, 2, 3))
        self.reset(np.arange(n))

    def _choreographies(self, slots):
        self.slots = sorted(slots)
        tracks = [np.radians(pi.resample(plen.targets(plen.motions()[k], self.joints), plen.STEP_MS / 1000)) for k in self.slots]
        tracks = [np.vstack([t, np.repeat(t[-1:], round(HOLD / pi.DT), 0)]) for t in tracks]
        self.length = np.array([len(t) for t in tracks])
        far = self.length.max() + max(pi.PREVIEW) + 1
        self.track = np.stack([np.vstack([t, np.repeat(t[-1:], far - len(t), 0)]) for t in tracks])
        self.low, self.high = np.radians(pi.stops(self.joints))
        self.track = np.clip(self.track, self.low, self.high)
        self.rate = np.gradient(self.track, axis=1) / pi.DT
        self.up_ref, self.height_ref, self.load_ref = self._reference()

    def _points(self):
        self.ghost_body = np.array([self.model.body(b).id for b in GHOST])
        self.ghost_at = self.model.body_ipos[self.ghost_body].copy()
        self.ghost_at[1, 2] += HEAD

    def _reference(self):
        m, d = self.model, mujoco.MjData(self.model)
        shape = self.track.shape[:2]
        up, height, load = np.zeros((*shape, 3)), np.zeros(shape), np.zeros((*shape, 2))
        self.ghost, self.ghost_foot = np.zeros((*shape, len(GHOST) + 2, 3)), np.zeros(shape, int)
        for k, track in enumerate(self.track):
            for t, pose in enumerate(track):
                if t and np.array_equal(pose, track[t - 1]):
                    up[k, t], height[k, t], load[k, t] = up[k, t - 1], height[k, t - 1], load[k, t - 1]
                    self.ghost[k, t], self.ghost_foot[k, t] = self.ghost[k, t - 1], self.ghost_foot[k, t - 1]
                    continue
                d.qpos[:7] = [0, 0, 0, 1, 0, 0, 0]
                d.qpos[self.qadr] = pose
                mujoco.mj_kinematics(m, d)
                normal = np.stack([d.site_xmat[s].reshape(3, 3)[:, 2] for s in self.sole])
                point = np.stack([d.site_xpos[s] for s in self.sole])
                w = np.array([.5, .5])
                for _ in range(8):
                    u = w @ normal
                    u /= np.linalg.norm(u)
                    low = point @ u
                    w = np.exp(-(low - low.min()) / 0.002)
                    w /= w.sum()
                up[k, t], height[k, t], load[k, t] = u, -low.min(), w
                stand, R = np.array([1 + u[2], u[1], -u[0], 0]), np.zeros(9)
                mujoco.mju_quat2Mat(R, stand / np.linalg.norm(stand))
                R, body = R.reshape(3, 3), d.xmat[self.ghost_body].reshape(-1, 3, 3)
                spots = np.vstack([d.xpos[self.ghost_body] + np.einsum("pij,pj->pi", body, self.ghost_at), point]) @ R.T
                self.ghost_foot[k, t] = foot = int(w[1] > w[0])
                self.ghost[k, t] = facing(spots - spots[len(GHOST) + foot], R[:, 0])
        smooth = np.ones(7) / 7
        pad = lambda a: np.pad(a, 3, mode="edge")
        load = np.stack([[np.convolve(pad(load[k, :, i]), smooth, "valid") for i in range(2)] for k in range(len(load))]).swapaxes(1, 2)
        return up, height, load

    def randomize(self, ids):
        r, c, m, g = self.realism, len(ids), self.model, self.rng
        one = lambda key, *shape: g.uniform(*r[key], size=(c, *shape))
        new = {"speed": one("speed", m.nu), "torque": one("torque", m.nu), "lash": one("lash", m.nu) / 2,
                   "delay": np.rint(one("delay", m.nu) / STEP).astype(int), "stiff": one("stiffness", m.nu),
                   "zero": g.uniform(-1, 1, (c, m.nu)) * r["zero"], "mass": one("mass", 1), "com": g.uniform(-1, 1, (c, 3)) * r["com"],
                   "mu": one("friction", 1), "mount": turn(g.uniform(-1, 1, (c, 3)) * r["mount"]),
                   "gyro_bias": g.normal(size=(c, 3)) * r["gyro_bias"], "accel_bias": g.normal(size=(c, 3)) * r["accel_bias"],
                   "arm": one("armature", m.nu), "links": 1 + g.uniform(-1, 1, (c, m.nbody)) * r["links"], "floor": one("floor", 1),
                   "ohm": one("supply", 1), "amp": one("current", 1), "base": one("load", 1), "phase": g.random((c, m.nu))}
        new["force"] = self.top * new["torque"]
        for key, value in new.items():
            self.robot.setdefault(key, np.zeros((self.n, *value.shape[1:]), value.dtype))[ids] = value
        force = new["force"]
        self.limit[ids, :, 0], self.limit[ids, :, 1] = -force, force
        self.damping[np.ix_(ids, self.vadr)] = force / new["speed"]
        self.gain[ids, :, 0], self.bias[ids, :, 1] = new["stiff"], -new["stiff"]
        self.armature[np.ix_(ids, self.vadr)] = m.dof_armature[self.vadr] * new["arm"]
        new["links"][:, self.torso] = new["mass"][:, 0]
        self.mass[ids] = m.body_mass * new["links"]
        self.inertia[ids] = m.body_inertia * new["links"][..., None]
        self.ipos[ids, self.torso] = m.body_ipos[self.torso] + new["com"]
        for geom in self.floor:
            self.friction[ids, geom, 0] = new["mu"][:, 0]
            self.solref[ids, geom, 0] = new["floor"][:, 0]
        self.b.set_const(np.sort(ids))

    def reset(self, ids, slots=None):
        ids = np.sort(np.asarray(ids))
        if not len(ids):
            return
        g, c = self.rng, len(ids)
        self.b.reset(ids, stage=mujoco.mjtStage.mjSTAGE_NONE)
        self.randomize(ids)
        if slots is None:
            slots = np.where(self.focus[ids], g.choice(len(self.slots), c, p=self.odds), g.integers(len(self.slots), size=c))
        self.k[ids] = slots
        start = np.where(g.random(c) < 0.5, 0, (g.random(c) * (self.length[slots] - 60)).astype(int)) if self.random_start else 0
        self.t[ids] = start
        pose = self.track[slots, self.t[ids]] + self.robot["zero"][ids]
        up = self.up_ref[slots, self.t[ids]]
        half = np.concatenate([1 + up[:, 2:], up[:, 1:2], -up[:, :1], np.zeros((c, 1))], -1)
        self.qpos[ids, :7] = np.concatenate([np.zeros((c, 2)), self.height_ref[slots, self.t[ids], None] + 0.004,
                                             half / np.linalg.norm(half, axis=-1, keepdims=True)], -1)
        self.qpos[np.ix_(ids, self.qadr)] = pose
        self.qvel[ids] = 0
        self.volt[ids] = 1
        self.ctrl[ids] = pose
        self.sent[ids] = pose[:, None]
        self.b.forward(ids)
        self.prev[ids] = 0
        self.last_sole[ids] = self.site[np.ix_(ids, self.sole)]
        self.tilt.reset(ids, up * pi.G)
        self.eyes.reset(ids, up)

    def observe(self):
        ahead = self.track[self.k[:, None], self.t[:, None] + np.array(pi.PREVIEW)]
        return self.eyes.observe(ahead, self.up_ref[self.k, self.t])

    def privileged(self):
        R, r = self.R, self.robot
        error = self.qpos[:, self.qadr] - self.track[self.k, self.t]
        return np.concatenate([
            R[:, 2], np.einsum("nij,ni->nj", R, self.qvel[:, :3]) * 3, self.qvel[:, 3:6] * .3, self.off * 30, self.load,
            error * 5, (self.height - self.height_ref[self.k, self.t])[:, None] * 50, (self.length[self.k] - self.t)[:, None] / 300,
            r["speed"] / 6 - 1, r["torque"] - 1, r["mass"] * 5 - 5, r["com"] * 100, r["mu"], r["zero"] * 20,
            (self.volt[:, None] - 1) * 5], -1)

    def sense(self, gyro, accel):
        r, g, q = self.robot, self.rng, self.realism
        gyro = np.einsum("nij,nj->ni", r["mount"], gyro) + r["gyro_bias"] + g.normal(size=gyro.shape) * q["gyro_noise"]
        accel = np.einsum("nij,nj->ni", r["mount"], accel) + r["accel_bias"] + g.normal(size=accel.shape) * q["accel_noise"]
        gyro, accel = np.clip(gyro, -8.7, 8.7) @ pi.SENSOR_TO_ROBOT.T, np.clip(accel, -39, 39) @ pi.SENSOR_TO_ROBOT.T
        self.eyes.see(self.tilt.update(gyro, accel), gyro)

    def step(self, raw):
        n, r = self.n, self.robot
        order = self.track[self.k, np.minimum(self.t + 1, self.track.shape[1] - 1)]
        action = self.eyes.act(raw)
        order[:, self.fix] += np.radians(action)
        order = np.clip(order, self.low, self.high)
        if self.realism["pwm"]:
            order = (np.round(order / PWM + r["phase"]) - r["phase"]) * PWM
        order = order + r["zero"]
        amps = r["base"][:, 0] + STALL * (np.abs(self.force) / r["force"]).sum(-1)
        volt = np.minimum(1 - r["ohm"][:, 0] * amps / VOLT, r["amp"][:, 0] / amps.clip(1e-6)).clip(0.3, 1)
        self.volt = 0.5 * self.volt + 0.5 * volt
        self.limit[:, :, 0], self.limit[:, :, 1] = -r["force"] * self.volt[:, None], r["force"] * self.volt[:, None]
        self.sent = np.roll(self.sent, 1, axis=1)
        self.sent[:, 0] = order
        gyro, accel = np.zeros((n, 3)), np.zeros((n, 3))
        for s in range(SUB):
            age = np.clip((r["delay"] - s + SUB - 1) // SUB, 0, self.sent.shape[1] - 1)
            wanted = np.take_along_axis(self.sent, age[:, None], 1)[:, 0]
            q = self.qpos[:, self.qadr]
            error = wanted - q
            self.ctrl[:] = q + np.sign(error) * np.maximum(np.abs(error) - r["lash"], 0)
            self.b.step()
            gyro += self.sensors[:, self.adr["gyro"]:self.adr["gyro"] + 3] / SUB
            accel += self.sensors[:, self.adr["accel"]:self.adr["accel"] + 3] / SUB
        self.t += 1
        if self.realism["push"]:
            hit = self.rng.random(n) < pi.DT / 3
            self.qvel[hit, :2] += self.rng.uniform(-1, 1, (hit.sum(), 2)) * self.realism["push"]
        self.sense(gyro, accel)
        return self._score(action)

    @property
    def R(self):
        return self.xmat[:, self.torso].reshape(-1, 3, 3)

    def _score(self, action):
        n, ref = self.n, (self.k, np.maximum(self.t - LATE, 0))
        up = self.R[:, 2]
        sole = self.site[:, self.sole]
        flat = self.sitemat[:, self.sole].reshape(n, 2, 3, 3)
        self.force_z = np.stack([np.linalg.norm(self.sensors[:, self.adr[s]:self.adr[s] + 3], axis=-1) for s in ("left_force", "right_force")], -1)
        self.load = self.force_z / self.weight
        touch = self.force_z > 0.05 * self.weight
        self.height = self.xpos[:, self.torso, 2] - sole[..., 2].min(-1)

        com = self.com[:, self.torso, :2]
        a, b = sole[:, 0, :2], sole[:, 1, :2]
        w = np.clip(((com - a) * (b - a)).sum(-1) / ((b - a) ** 2).sum(-1).clip(1e-9), 0, 1)
        w = np.where(touch.all(-1), w, np.where(touch[:, 0], 0.0, 1.0))
        ahead = flat[np.arange(n), (w > 0.5).astype(int), :2, 0]
        ahead = ahead / np.linalg.norm(ahead, axis=-1, keepdims=True).clip(1e-6)
        d = com - (a + w[:, None] * (b - a))
        local = np.stack([(d * ahead).sum(-1), d[:, 1] * ahead[:, 0] - d[:, 0] * ahead[:, 1]], -1)
        self.off, size = local, 0.6 * np.array([0.042, 0.021])
        outside = np.linalg.norm(np.maximum(np.abs(self.off) - size, 0), axis=-1)

        angle = np.arccos(np.clip((up * self.up_ref[ref]).sum(-1), -1, 1))
        now, (last, older) = action / pi.MAX_FIX, (self.prev[:, 0], self.prev[:, 1])
        move = np.linalg.norm((sole - self.last_sole)[..., :2], axis=-1) / pi.DT
        effort = self.force / self.limit[:, :, 1]
        spots = self.xpos[:, self.ghost_body] + np.einsum("npij,pj->npi", self.xmat[:, self.ghost_body].reshape(n, -1, 3, 3), self.ghost_at)
        spots = np.concatenate([spots, sole], 1)
        spots = facing(spots - sole[np.arange(n), self.ghost_foot[ref]][:, None], self.R[:, :, 0])
        self.error = np.linalg.norm(spots - self.ghost[ref], axis=-1)
        self.gap = clearance(sole, flat, self.shape)
        self.miss = ((self.qpos[:, self.qadr[self.fix]] - self.track[ref][:, self.fix]) ** 2).mean(-1)
        self.terms = {
            "ghost": ghost_score(self.error),
            "posture": np.exp(-(angle / 0.20) ** 2),
            "balance": np.exp(-(outside / 0.012) ** 2),
            "steady": np.exp(-((self.qvel[:, 3:5] / 1.5) ** 2).sum(-1)),
            "height": np.exp(-((self.height - self.height_ref[ref]) / 0.015) ** 2),
            "stepping": 1 - np.abs(self.load / self.load.sum(-1, keepdims=True).clip(0.1) - self.load_ref[ref]).mean(-1),
            "style": np.exp(-(now ** 2).mean(-1) / 0.15),
            "jerk": ((now - last) ** 2).sum(-1) * 2 + ((now - 2 * last + older) ** 2).sum(-1),
            "slip": np.clip((move * touch).sum(-1) / 0.1, 0, 3),
            "effort": (effort ** 2).mean(-1),
            "impact": np.clip(self.load.sum(-1) - 1.6, 0, 3),
            "feet": np.clip(1 - self.gap / APART, 0, 3),
            "legs": np.exp(-self.miss / TRUE ** 2),
            "pace": np.exp(-((self.qvel[:, self.vadr[self.fix]] - self.rate[ref][:, self.fix]) ** 2).mean(-1) / PACE ** 2)}
        self.prev[:, 1], self.prev[:, 0] = last, now
        self.last_sole[:] = sole
        reward = sum(WEIGHTS[key] * value for key, value in self.terms.items())
        fell = (angle > np.radians(50)) | (self.height < 0.55 * self.height_ref[ref]) | ~np.isfinite(reward)
        reward = np.where(fell, FALL, np.nan_to_num(reward))
        done = self.t >= self.length[self.k] - 1
        return reward, fell, done & ~fell
