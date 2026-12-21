import sys
from pathlib import Path

import mujoco
import numpy as np
from mujoco import batch

ROOT = Path(__file__).parent.parent
sys.path[:0] = [str(ROOT / "src" / "pi")]
import plen                                                    # noqa: E402
import policy as pi                                            # noqa: E402

STEP = 0.004
SUB = round(pi.DT / STEP)
HOLD = 0.6

EXCLUDED = {"58", "59", "17", "19", "1A", "1C", "2E", "30"}
HELD_OUT = {"04", "08", "0C", "15", "1F", "23", "2B", "49", "4B", "56"}

RANDOM = dict(
    speed=(3.0, 9.1), torque=(0.75, 1.05), lash=(0.026, 0.069), delay=(0.040, 0.096), stiffness=(2.0, 4.5),
    zero=np.radians(2.0),
    mass=(0.9, 1.12), com=0.006, friction=(0.45, 1.1),
    mount=np.radians(3.0), gyro_bias=0.03, gyro_noise=0.06, accel_noise=0.5, accel_bias=0.3, push=0.12,
    armature=(0.5, 3.0),
    links=0.10,
    floor=(0.008, 0.03),
    supply=(0.05, 0.25), current=(3.0, 8.0), load=(0.0, 1.0),
    pwm=True)
IDEAL = dict(
    speed=(10.47, 10.47), torque=(1, 1), lash=(0, 0), delay=(0, 0), stiffness=(3, 3), zero=0, mass=(1, 1), com=0,
    friction=(0.8, 0.8), mount=0, gyro_bias=0, gyro_noise=0, accel_noise=0, accel_bias=0, push=0,
    armature=(1, 1), links=0, floor=(0.02, 0.02), supply=(0, 0), current=(1e9, 1e9), load=(0, 0), pwm=False)
VOLT, STALL = 5.0, 0.75
PWM = np.radians(20000 / 4096 / plen.US_PER_DEG)

WEIGHTS = dict(posture=2.0, balance=1.0, steady=0.5, height=0.4, stepping=0.5, style=0.6,
               jerk=-0.25, slip=-0.3, effort=-0.1, impact=-0.1, drift=0.4)
DRIFT_TAU = 1.0                                                # s: memoria de la integral de inclinacion
DRIFT_SIGMA = 0.08                                             # rad: inclinacion media aceptada (~4.6 grados)
# --- Recompensa PID: r = KP*P(dts) + KI*I(dts) + KD*D(dts) (Env(..., reward="pid")); cada distribucion en [0, 1] ---
# Escalas tensorizadas: una por eje fisico, sacadas de la fisica del robot (LIPM con torso a 0.176 m, pie 0.042 x 0.021 m
# con 60 % de margen, banda muerta del MG90S) o del p90 de la postura fija, nunca de la red ya entrenada (ML/audit_pid.py)
PID_GAINS = dict(P=1.5, I=0.5, D=1.5)                          # D es lo que mejor predice la caida (AUC 0.88-0.95), I lo que peor
TILT = (0.14, 0.07)                                            # rad (pitch, roll) = 0.6 * (0.042, 0.021) / 0.176: margen estatico
SPIN = (0.54, 1.07)                                            # rad/s (roll, pitch) = omega * margen, omega = sqrt(g / 0.176)
P_PARTS = dict(tilt=(3.0, TILT), support=(2.0, 0.012), joints=(1.5, 0.10), height=(1.0, 0.008))
                                                               # error: (peso, escala). joints = q - coreografia, ya incluye la accion
I_TAUS = (0.3, 1.0)                                            # s: memoria corta y larga; la larga no pasa del horizonte de gamma (1.3 s)
I_PARTS = dict(tilt=(3.0, TILT), joints=(1.5, 0.10), height=(1.0, 0.008), path=(1.0, 0.03))
I_CLAMP = 4.0                                                  # cada media se satura en 4 escalas (solo importa para el critico)
D_HORIZON = 0.15                                               # s: prediccion del error, ~ 1/omega = 0.134 s
D_FILTER = 0.03                                                # s: filtro de la derivada (sin ruido de sensor en la recompensa)
D_PARTS = dict(tilt=(3.0, TILT), capture=(2.0, 0.012), joints=(1.0, 1.0), action=(1.0, 0.25), spin=(1.0, SPIN))
                                                               # joints = derivada del error del servo (q - orden): lazo cerrado
                                                               # action >= 0.1 (banda muerta / MAX_FIX); 0.25 y joints 1.0 dejan
                                                               # k(p50) ~ 0.5 con el ruido inicial de PPO, no en el piso
PID_FLOOR = 0.05                                               # piso de cada nucleo: un error disparado no apaga la media geometrica
FALL = -20.0
UPRIGHT = 0.5                                                  # guia amplia entre 15 y 50 grados, fuera de terms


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
    QUAT = {"xmat": "xquat", "site_xmat": "site_xquat"}
    PUSH = ("qpos", "qvel", "ctrl")
    FIELDS = ("dof_damping", "actuator_forcerange", "actuator_gainprm", "actuator_biasprm", "body_mass", "body_ipos",
              "geom_friction", "dof_armature", "body_inertia", "geom_solref")

    def __init__(self, m, nsim):
        import warp as wp
        import mujoco_warp as mjw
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


class Env:
    def __init__(self, n, slots, seed=0, realism=RANDOM, threads=None, random_start=True, warp=None, tilt="vector",
                 reward="clasica"):
        assert reward in ("clasica", "pid"), reward
        self.n, self.realism, self.rng, self.random_start = n, realism, np.random.default_rng(seed), random_start
        self.reward_kind = reward
        self.weights = WEIGHTS if reward == "clasica" else PID_GAINS
        self.model = m = build()
        self.joints = [m.actuator(i).name for i in range(m.nu)]
        warp = cuda() if warp is None else warp
        self.b = WarpBatch(m, n) if warp else batch.Batch(m, nsim=n, **({"nthread": threads} if threads else {}))
        self.qadr = np.array([m.joint(j).qposadr[0] for j in self.joints])
        self.vadr = np.array([m.joint(j).dofadr[0] for j in self.joints])
        self.fix = np.array([self.joints.index(j) for j in pi.CORRECTED])
        self.torso = m.body("torso").id
        self.sole = [m.site(f"{s}_sole").id for s in ("left", "right")]
        self.weight = m.body_mass.sum() * pi.G
        self.top = m.actuator_forcerange[0, 1]

        self.slots = sorted(slots)
        tracks = [np.radians(pi.resample(plen.targets(plen.motions()[k], self.joints), plen.STEP_MS / 1000)) for k in self.slots]
        tracks = [np.vstack([t, np.repeat(t[-1:], round(HOLD / pi.DT), 0)]) for t in tracks]
        self.length = np.array([len(t) for t in tracks])
        far = self.length.max() + max(pi.PREVIEW) + 1
        self.track = np.stack([np.vstack([t, np.repeat(t[-1:], far - len(t), 0)]) for t in tracks])
        self.low, self.high = np.radians(pi.stops(self.joints))
        self.track = np.clip(self.track, self.low, self.high)
        self.up_ref, self.height_ref, self.load_ref = self._reference()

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

        self.tilt, self.eyes = pi.Tilt(n), pi.Observer(n, tilt)
        self.k, self.t = np.zeros(n, int), np.zeros(n, int)
        self.sent = np.zeros((n, 8, m.nu))
        self.volt = np.ones(n)
        self.robot = {}
        self.odds = np.full(len(self.slots), 1 / len(self.slots))
        self.focus = np.zeros(n, bool)
        self.prev = np.zeros((n, 2, len(self.fix)))
        self.last_sole = np.zeros((n, 2, 3))
        self.drift = np.zeros(n)                               # integral con olvido de la inclinacion (rad)
        self.pid = dict(                                       # estado de I(dts) y D(dts); se limpia en reset, va al critico
            tilt=np.zeros((n, len(I_TAUS), 2)),
            joints=np.zeros((n, len(I_TAUS), m.nu)), height=np.zeros((n, len(I_TAUS))), path=np.zeros((n, len(I_TAUS))),
            e_tilt=np.zeros((n, 2)), de_tilt=np.zeros((n, 2)), e_joints=np.zeros((n, m.nu)), de_joints=np.zeros((n, m.nu)),
            com=np.zeros((n, 2)), fresh=np.ones(n, bool))
        self.reset(np.arange(n))
        self._score(np.zeros((n, len(self.fix))))             # define terms, load, off y height para critic()

    def _reference(self):
        m, d = self.model, mujoco.MjData(self.model)
        shape = self.track.shape[:2]
        up, height, load = np.zeros((*shape, 3)), np.zeros(shape), np.zeros((*shape, 2))
        for k, track in enumerate(self.track):
            for t, pose in enumerate(track):
                if t and np.array_equal(pose, track[t - 1]):
                    up[k, t], height[k, t], load[k, t] = up[k, t - 1], height[k, t - 1], load[k, t - 1]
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
        smooth = np.ones(7) / 7
        pad = lambda a: np.pad(a, 3, mode="edge")
        load = np.stack([[np.convolve(pad(load[k, :, i]), smooth, "valid") for i in range(2)] for k in range(len(load))]).swapaxes(1, 2)
        return up, height, load

    def randomize(self, ids):
        r, c, m, g = self.realism, len(ids), self.model, self.rng
        one = lambda key, *shape: g.uniform(*r[key], size=(c, *shape))
        new = dict(speed=one("speed", m.nu), torque=one("torque", m.nu), lash=one("lash", m.nu) / 2,
                   delay=np.rint(one("delay", m.nu) / STEP).astype(int), stiff=one("stiffness", m.nu),
                   zero=g.uniform(-1, 1, (c, m.nu)) * r["zero"], mass=one("mass", 1), com=g.uniform(-1, 1, (c, 3)) * r["com"],
                   mu=one("friction", 1), mount=turn(g.uniform(-1, 1, (c, 3)) * r["mount"]),
                   gyro_bias=g.normal(size=(c, 3)) * r["gyro_bias"], accel_bias=g.normal(size=(c, 3)) * r["accel_bias"],
                   arm=one("armature", m.nu), links=1 + g.uniform(-1, 1, (c, m.nbody)) * r["links"], floor=one("floor", 1),
                   ohm=one("supply", 1), amp=one("current", 1), base=one("load", 1), phase=g.random((c, m.nu)))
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
        self.drift[ids] = 0
        for key, value in self.pid.items():
            value[ids] = key == "fresh"                        # integrales y derivadas a 0; la primera derivada no cuenta
        self.last_sole[ids] = self.site[np.ix_(ids, self.sole)]
        self.tilt.reset(ids, up * pi.G)
        self.eyes.reset(ids, up)

    def observe(self):
        ahead = self.track[self.k[:, None], self.t[:, None] + np.array(pi.PREVIEW)]
        return self.eyes.observe(ahead, self.up_ref[self.k, self.t])

    def critic_blocks(self):
        """Estado completo de MuJoCo para el critico: (valores, como se refleja en el espejo)."""
        R, r, n = self.R, self.robot, self.n
        body = lambda v: np.einsum("nij,n...i->n...j", R, v)  # de mundo a ejes del torso
        q, ref = self.qpos[:, self.qadr], (self.k, self.t)
        sole = self.site[:, self.sole] - self.xpos[:, self.torso, None]
        return [
            (R[:, 2], "vec"), (self.tilt.up, "vec"), (self.up_ref[ref], "vec"),
            (body(self.qvel[:, :3]) * 3, "vec"), (self.qvel[:, 3:6] * .3, "spin"),
            (body(self.com[:, self.torso] - self.xpos[:, self.torso]) * 20, "vec"), (self.off * 30, "plane"),
            (self.height[:, None] * 10, "one"), ((self.height - self.height_ref[ref])[:, None] * 50, "one"),
            (body(sole) * 5, "feet_vec"), (np.einsum("nij,nfi->nfj", R, self.sitemat[:, self.sole].reshape(n, 2, 3, 3)[..., 2]), "feet_vec"),
            (self.load, "feet"), (self.load_ref[ref], "feet"),
            (q, "joints"), (self.qvel[:, self.vadr] * .1, "joints"), ((q - self.track[ref]) * 5, "joints"),
            ((self.sent[:, 0] - q) * 5, "joints"), (self.force / self.limit[:, :, 1], "joints"),
            ((self.length[self.k] - self.t)[:, None] / 300, "one"), (np.stack(list(self.terms.values()), -1), "one"),
            (r["speed"] / 6 - 1, "joints+"), (r["torque"] - 1, "joints+"), (r["lash"] * 30, "joints+"),
            (r["delay"] * STEP * 20, "joints+"), (r["stiff"] / 3 - 1, "joints+"), (r["arm"] - 1, "joints+"),
            (r["zero"] * 20, "joints"), ((r["links"] - 1) * 10, "bodies+"),
            (r["mass"] * 5 - 5, "one"), (r["com"] * 100, "vec"), (r["mu"], "one"), (r["floor"] * 50, "one"),
            ((r["mount"] - np.eye(3)).reshape(n, 9) * 20, "sensor_mat"), (r["gyro_bias"] * 10, "sensor_spin"),
            (r["accel_bias"] * 3, "sensor_vec"), (r["ohm"] * 5, "one"), (r["amp"] / 5, "one"), (r["base"], "one"),
            ((self.volt[:, None] - 1) * 5, "one")] + self.pid_blocks()

    def pid_blocks(self):
        """Estado interno de I(dts) y D(dts): sin el, la recompensa no seria markoviana para el critico."""
        if self.reward_kind != "pid":
            return []
        s, k = self.pid, len(I_TAUS)
        return [(s["tilt"] / np.array(I_PARTS["tilt"][1]) / I_CLAMP, "plane"),
                *[(s["joints"][:, i] / I_PARTS["joints"][1] / I_CLAMP, "joints") for i in range(k)],
                (s["height"] / I_PARTS["height"][1] / I_CLAMP, "one"), (s["path"] / I_PARTS["path"][1] / I_CLAMP, "one"),
                (s["de_tilt"] * D_HORIZON / np.array(D_PARTS["tilt"][1]), "plane"), (s["de_joints"] / D_PARTS["joints"][1], "joints")]

    def critic(self):
        return np.concatenate([v.reshape(self.n, -1) for v, _ in self.critic_blocks()], -1)

    def critic_mirror(self):
        """Permutacion y signo que reflejan critic() respecto al plano sagital (izquierda <-> derecha)."""
        def swap(names):
            return np.array([names.index(x.replace("left", "@").replace("right", "left").replace("@", "right")) for x in names])
        joints, bodies = swap(self.joints), swap([self.model.body(i).name for i in range(self.model.nbody)])
        p = np.array([-1, 1, 1.])                              # MPU6050: X = izquierda
        kinds = dict(one=([0], [1]), vec=([0, 1, 2], [1, -1, 1]), spin=([0, 1, 2], [-1, 1, -1]), plane=([0, 1], [1, -1]),
                     feet=([1, 0], [1, 1]), feet_vec=([3, 4, 5, 0, 1, 2], [1, -1, 1] * 2), joints=(joints, -np.ones(len(joints))),
                     **{"joints+": (joints, np.ones(len(joints))), "bodies+": (bodies, np.ones(len(bodies)))},
                     sensor_vec=([0, 1, 2], p), sensor_spin=([0, 1, 2], -p), sensor_mat=(range(9), np.outer(p, p).ravel()))
        perm, sign, at = [], [], 0
        for value, kind in self.critic_blocks():
            width = value.reshape(self.n, -1).shape[1]
            base, s = kinds[kind]
            reps = width // len(base)                          # "one" con varias columnas: cada una es escalar
            assert reps * len(base) == width, kind
            for k in range(reps):
                perm.append(np.asarray(base) + at + k * len(base))
                sign.append(np.asarray(s, float))
            at += width
        return np.concatenate(perm), np.concatenate(sign)

    def sense(self, gyro, accel):
        r, g, q = self.robot, self.rng, self.realism
        gyro = np.einsum("nij,nj->ni", r["mount"], gyro) + r["gyro_bias"] + g.normal(size=gyro.shape) * q["gyro_noise"]
        accel = np.einsum("nij,nj->ni", r["mount"], accel) + r["accel_bias"] + g.normal(size=accel.shape) * q["accel_noise"]
        gyro, accel = np.clip(gyro, -8.7, 8.7) @ pi.SENSOR_TO_ROBOT.T, np.clip(accel, -39, 39) @ pi.SENSOR_TO_ROBOT.T
        self.eyes.see(self.tilt.update(gyro, accel), gyro, accel)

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
        n, ref = self.n, (self.k, self.t)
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
        lam = np.exp(-pi.DT / DRIFT_TAU)                       # I_t = lam I_(t-1) + (1 - lam) angulo_t: acotada por el maximo
        self.drift = lam * self.drift + (1 - lam) * angle
        self.terms = dict(
            posture=np.exp(-(angle / 0.15) ** 2),
            balance=np.exp(-(outside / 0.012) ** 2),
            steady=np.exp(-((self.qvel[:, 3:5] / 1.5) ** 2).sum(-1)),
            height=np.exp(-((self.height - self.height_ref[ref]) / 0.015) ** 2),
            stepping=1 - np.abs(self.load / self.load.sum(-1, keepdims=True).clip(0.1) - self.load_ref[ref]).mean(-1),
            style=np.exp(-(now ** 2).mean(-1) / 0.15) * np.exp(-(angle / 0.25) ** 2),   # inclinado puede corregir mas
            jerk=((now - last) ** 2).sum(-1) * 2 + ((now - 2 * last + older) ** 2).sum(-1),
            slip=np.clip((move * touch).sum(-1) / 0.1, 0, 3),
            effort=(effort ** 2).mean(-1),
            impact=np.clip(self.load.sum(-1) - 1.6, 0, 3),
            drift=np.exp(-(self.drift / DRIFT_SIGMA) ** 2))   # deriva lenta que posture no castiga; va al critico
        self.upright = self.terms["posture"]                   # calidad del seguimiento para el curriculo de train.py
        if self.reward_kind == "pid":
            self.terms = self._pid(up, now, last, older, move, touch, local, size)
        self.prev[:, 1], self.prev[:, 0] = last, now
        self.last_sole[:] = sole
        reward = sum(self.weights[key] * value for key, value in self.terms.items())
        if self.reward_kind == "clasica":
            reward = reward + UPRIGHT * np.exp(-(angle / 0.5) ** 2)
        fell = (angle > np.radians(50)) | (self.height < 0.55 * self.height_ref[ref]) | ~np.isfinite(reward)
        reward = np.where(fell, FALL, np.nan_to_num(reward))
        done = self.t >= self.length[self.k] - 1
        return reward, fell, done & ~fell

    def _pid(self, up, now, last, older, move, touch, local, size):
        """P(dts), I(dts) y D(dts): tres distribuciones en [0, 1] de los errores del robot frente a la coreografia.

        Cada distribucion junta varios errores con nucleos gaussianos k = exp(-(e/escala)^2) y los agrega con la media
        de la media aritmetica y la geometrica ponderadas: la aritmetica da gradiente aunque falle un error, la
        geometrica exige que ninguno se dispare.
        """
        s, n, ref, dt = self.pid, self.n, (self.k, self.t), pi.DT
        R = self.R
        # errores en ejes del torso (pitch, roll): el signo dice hacia donde cae, no solo cuanto
        e_tilt = np.einsum("nij,ni->nj", R, up - self.up_ref[ref])[:, :2]
        e_support = np.sign(local) * np.maximum(np.abs(local) - size, 0)   # CoM fuera de la zona segura sobre el pie
        e_joints = self.qpos[:, self.qadr] - self.track[ref] - self.robot["zero"]
        e_height = self.height - self.height_ref[ref]
        e_servo = self.qpos[:, self.qadr] - self.sent[:, 0]                    # lazo cerrado del actuador: posicion - orden

        def blend(parts, raw):
            # nucleo gaussiano por error; las integrales traen un eje de memorias (n, 2) que se promedia
            # escala por eje: un error (n, ..., ejes) se divide por su tensor de escalas (ejes,) antes del nucleo
            values = {key: np.exp(-np.square(e / np.array(parts[key][1]))).reshape(n, -1).mean(-1) for key, e in raw.items()}
            w = np.array([parts[k][0] for k in values])
            k = np.stack([values[key] for key in values], -1).clip(PID_FLOOR, 1)
            arith = (k * w).sum(-1) / w.sum()
            geom = np.exp((np.log(k) * w).sum(-1) / w.sum())
            return 0.5 * (arith + geom)

        # P: error instantaneo de la accion concatenada (estado que deja + correccion que pide)
        raw = self.pid_raw = dict(P=dict(
            tilt=e_tilt, support=np.linalg.norm(e_support, axis=-1),
            joints=np.sqrt((e_joints ** 2).mean(-1)), height=e_height))
        P = blend(P_PARTS, raw["P"])

        # I: integrales con olvido en dos memorias, en el tiempo y a lo largo del camino que recorren los pies
        lam = np.exp(-dt / np.array(I_TAUS))
        def integrate(key, e):
            limit = I_CLAMP * np.array(I_PARTS[key][1])
            shape = (1, -1) + (1,) * (e.ndim - 1)
            s[key] = np.clip(lam.reshape(shape) * s[key] + (1 - lam.reshape(shape)) * e[:, None], -limit, limit)
            return s[key]
        tilt_i = integrate("tilt", e_tilt)
        joints_i, height_i = integrate("joints", e_joints), integrate("height", e_height)
        step = (move * touch).sum(-1) * dt                     # m que resbalan los pies apoyados en este paso
        s["path"] = np.clip(lam * s["path"] + step[:, None], 0, I_CLAMP * I_PARTS["path"][1])   # error por posicion
        raw["I"] = dict(tilt=tilt_i,
                        joints=np.sqrt((joints_i ** 2).mean(-1)), height=height_i, path=s["path"].copy())
        I = blend(I_PARTS, raw["I"])

        # D: derivadas filtradas para predecir el error D_HORIZON s antes de que ocurra
        a = dt / (D_FILTER + dt)
        fresh = s["fresh"][:, None]
        for key, e in (("tilt", e_tilt), ("joints", e_servo)):
            diff = np.where(fresh, 0.0, (e - s[f"e_{key}"]) / dt)
            s[f"de_{key}"] = (1 - a) * s[f"de_{key}"] + a * diff
            s[f"e_{key}"] = e
        com = self.com[:, self.torso, :2]
        v_com = np.where(fresh, 0.0, (com - s["com"]) / dt)
        s["com"] = com.copy()                                  # com es vista del buffer de MuJoCo
        omega = np.sqrt(pi.G / np.maximum(self.height, 0.05))  # punto de captura: donde hay que pisar para frenar
        capture = np.linalg.norm(np.maximum(np.abs(local + v_com / omega[:, None]) - size, 0), axis=-1)
        s["fresh"][:] = False
        raw["D"] = dict(tilt=e_tilt + D_HORIZON * s["de_tilt"], capture=capture,
                        joints=np.sqrt((s["de_joints"] ** 2).mean(-1)),
                        action=np.sqrt(((now - last) ** 2).mean(-1) + ((now - 2 * last + older) ** 2).mean(-1)),
                        spin=self.qvel[:, 3:5])                     # velocidad angular (roll, pitch) del torso
        D = blend(D_PARTS, raw["D"])
        return dict(P=P, I=I, D=D)
