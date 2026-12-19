"""Muchos PLEN2 a la vez, cada uno con sus propios defectos, haciendo coreografias. Para entrenar y para evaluar.

La red solo ve lo que vera en el robot real (src/pi/policy.py): IMU, sus acciones anteriores y la coreografia.
"""
import sys
from pathlib import Path

import mujoco
import numpy as np
from mujoco import batch

ROOT = Path(__file__).parent.parent
sys.path[:0] = [str(ROOT / "src" / "pi"), str(ROOT / "src" / "sim")]
import plen                                                    # noqa: E402
import policy as pi                                            # noqa: E402

STEP = 0.004                   # s de fisica
SUB = round(pi.DT / STEP)
HOLD = 0.6                     # s quieto al final de cada coreografia

# Levantarse del suelo es otra tarea; en las demas excluidas los brazos golpean la mochila y las piernas no lo arreglan.
EXCLUDED = {"58", "59", "17", "19", "1A", "1C", "2E", "30"}
# Nunca se usan al entrenar: sirven para saber si la red generaliza a movimientos que no ha visto.
HELD_OUT = {"04", "08", "0C", "15", "1F", "23", "2B", "49", "4B", "56"}

# --- Realismo. Servos: MG90S medidos por PLEN-ISAAC (4.45-9.13 rad/s, holgura 0.026-0.069 rad, retardo 40-96 ms);
# el limite bajo de velocidad baja a 3 porque con carga van mas lentos. El resto son margenes prudentes ---
RANDOM = dict(
    speed=(3.0, 9.1), torque=(0.75, 1.05), lash=(0.026, 0.069), delay=(0.040, 0.096), stiffness=(2.0, 4.5),
    zero=np.radians(2.0),      # error al montar cada horn
    mass=(0.9, 1.12), com=0.006, friction=(0.45, 1.1),
    mount=np.radians(3.0), gyro_bias=0.03, gyro_noise=0.06, accel_noise=0.5, accel_bias=0.3, push=0.12,
    armature=(0.5, 3.0),       # inercia del motor vista a traves de la reductora, por servo (x 1e-4 kg m2)
    links=0.10,                # error de masa de cada pieza impresa y servo
    floor=(0.008, 0.03),       # constante de tiempo del contacto pie-suelo: baldosa ... alfombra
    # Fuente de los servos (portapilas 2x18650 y regulador de la shield, sin medir): cae con la corriente total
    supply=(0.05, 0.25), current=(3.0, 8.0), load=(0.0, 1.0),     # ohmios, limite de A, A de la Pi si comparte fuente
    pwm=True)                  # el PCA9685 a 50 Hz solo da pasos de 4.9 us (~0.47 grados)
# Mismo robot sin defectos, con servo de catalogo: para medir cuanto cuesta el realismo
IDEAL = dict(
    speed=(10.47, 10.47), torque=(1, 1), lash=(0, 0), delay=(0, 0), stiffness=(3, 3), zero=0, mass=(1, 1), com=0,
    friction=(0.8, 0.8), mount=0, gyro_bias=0, gyro_noise=0, accel_noise=0, accel_bias=0, push=0,
    armature=(1, 1), links=0, floor=(0.02, 0.02), supply=(0, 0), current=(1e9, 1e9), load=(0, 0), pwm=False)
VOLT, STALL = 5.0, 0.75        # V sin carga; A de un MG90S bloqueado (hoja de datos: 0.7-0.9 A)
PWM = np.radians(20000 / 4096 / plen.US_PER_DEG)

WEIGHTS = dict(posture=2.0, balance=1.0, steady=0.5, height=0.4, stepping=0.5, style=0.6,
               jerk=-0.15, slip=-0.3, effort=-0.1, impact=-0.1)
FALL = -8.0


def build():
    """El robot de sim/ con solo los pies (y el suelo) chocando, que es lo que hace falta para equilibrarse."""
    import build_model
    spec = build_model.build()
    spec.option.timestep = STEP
    spec.option.iterations = 8
    for geom in spec.geoms:
        foot = "/foot_" in (geom.name or "")
        if geom.name != "floor":
            geom.contype, geom.conaffinity = (1, 1) if foot else (0, 0)       # los pies tambien chocan entre si
    model = spec.compile()
    for side in ("left", "right"):
        body = spec.body(f"{side}_foot_roll")
        sole = spec.geom(f"{side}_foot_roll/foot_{side}")
        g = model.geom(sole.name)                              # centro de la cara de abajo del pie, en ejes de su cuerpo
        mesh, R = model.mesh(g.dataid[0]), np.zeros(9)
        mujoco.mju_quat2Mat(R, g.quat)
        points = model.mesh_vert[mesh.vertadr[0]:mesh.vertadr[0] + mesh.vertnum[0]] @ R.reshape(3, 3).T + g.pos
        low, high = points.min(0), points.max(0)
        body.add_site(name=f"{side}_sole", pos=[*(low + high)[:2] / 2, low[2]], quat=[1, 0, 0, 0])
        spec.add_sensor(name=f"{side}_force", type=mujoco.mjtSensor.mjSENS_CONTACT, objtype=mujoco.mjtObj.mjOBJ_GEOM,
                        objname=sole.name, reftype=mujoco.mjtObj.mjOBJ_GEOM, refname="floor", intprm=[1 << 1, 3, 1])
    return spec.compile()


def cuda():
    """Hay GPU NVIDIA con MuJoCo Warp instalado."""
    try:
        import warp as wp
        return wp.is_cuda_available()
    except ImportError:
        return False


def quat2mat(q):
    """Cuaterniones (w, x, y, z) a matrices de giro aplanadas (..., 9), por lotes."""
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                     2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                     2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)


class WarpBatch:
    """Lo que Env usa de mujoco.batch.Batch, con la fisica en la GPU (MuJoCo Warp, float32).

    Env sigue en numpy, compartiendo pi/policy.py con la Raspberry: antes de cada paso se suben qpos, qvel y ctrl,
    y despues se bajan las variables que Env lee."""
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
        self.m.opt.warn_overflow &= ~mjw.OverflowType.ITERATIONS    # 8 iteraciones, como en el procesador: aviso esperado
        self.host, self.fields, self.graph = {}, {}, None
        if wp.get_device().is_cuda:                            # un paso entero como grafo CUDA: sin coste de lanzar kernels
            mjw.step(self.m, self.d)                           # compila antes de capturar; Env reinicia todo despues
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
        if "actuator_forcerange" in self.fields:                # cambia en cada paso con el voltaje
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
    """Matrices de giro pequeno, por lotes."""
    x, y, z = np.moveaxis(axis_angle, -1, 0)
    o = np.zeros_like(x)
    return np.eye(3) + np.stack([np.stack([o, -z, y], -1), np.stack([z, o, -x], -1), np.stack([-y, x, o], -1)], -2)


class Env:
    def __init__(self, n, slots, seed=0, realism=RANDOM, threads=None, random_start=True, warp=None):
        self.n, self.realism, self.rng, self.random_start = n, realism, np.random.default_rng(seed), random_start
        self.model = m = build()
        self.joints = [m.actuator(i).name for i in range(m.nu)]
        warp = cuda() if warp is None else warp                # warp=True sin GPU: MuJoCo Warp en el procesador (pruebas)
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

        self.tilt, self.eyes = pi.Tilt(n), pi.Observer(n)
        self.k, self.t = np.zeros(n, int), np.zeros(n, int)
        self.sent = np.zeros((n, 8, m.nu))                     # ultimas ordenes, para el retardo
        self.volt = np.ones(n)                                 # voltaje de los servos / VOLT
        self.robot = {}
        self.odds = np.full(len(self.slots), 1 / len(self.slots))     # reparto de coreografias de los robots de refuerzo
        self.focus = np.zeros(n, bool)                         # robots de refuerzo; los demas las practican todas por igual
        self.prev = np.zeros((n, 2, len(self.fix)))
        self.last_sole = np.zeros((n, 2, 3))
        self.reset(np.arange(n))

    # ---- referencia ----
    def _reference(self):
        """Postura que deberia tener el torso si el pie (o pies) de apoyo pisan planos."""
        m, d = self.model, mujoco.MjData(self.model)
        shape = self.track.shape[:2]
        up, height, load = np.zeros((*shape, 3)), np.zeros(shape), np.zeros((*shape, 2))
        for k, track in enumerate(self.track):
            for t, pose in enumerate(track):
                if t and np.array_equal(pose, track[t - 1]):      # 64 % de los fotogramas repiten el anterior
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

    # ---- un robot distinto para cada simulacion ----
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
        # giro minimo que lleva "arriba" del torso a la vertical del mundo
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

    # ---- lo que ve la red ----
    def observe(self):
        ahead = self.track[self.k[:, None], self.t[:, None] + np.array(pi.PREVIEW)]
        return self.eyes.observe(ahead, self.up_ref[self.k, self.t])

    def privileged(self):
        """Lo que solo sabe el critico durante el entrenamiento."""
        R, r = self.R, self.robot
        error = self.qpos[:, self.qadr] - self.track[self.k, self.t]
        return np.concatenate([
            R[:, 2], np.einsum("nij,ni->nj", R, self.qvel[:, :3]) * 3, self.qvel[:, 3:6] * .3, self.off * 30, self.load,
            error * 5, (self.height - self.height_ref[self.k, self.t])[:, None] * 50, (self.length[self.k] - self.t)[:, None] / 300,
            r["speed"] / 6 - 1, r["torque"] - 1, r["mass"] * 5 - 5, r["com"] * 100, r["mu"], r["zero"] * 20,
            (self.volt[:, None] - 1) * 5], -1)

    def sense(self, gyro, accel):
        """IMU con sus defectos, ya girado a ejes del robot igual que en la Raspberry."""
        r, g, q = self.robot, self.rng, self.realism
        gyro = np.einsum("nij,nj->ni", r["mount"], gyro) + r["gyro_bias"] + g.normal(size=gyro.shape) * q["gyro_noise"]
        accel = np.einsum("nij,nj->ni", r["mount"], accel) + r["accel_bias"] + g.normal(size=accel.shape) * q["accel_noise"]
        gyro, accel = np.clip(gyro, -8.7, 8.7) @ pi.SENSOR_TO_ROBOT.T, np.clip(accel, -39, 39) @ pi.SENSOR_TO_ROBOT.T
        self.eyes.see(self.tilt.update(gyro, accel), gyro)

    # ---- un paso de 20 ms ----
    def step(self, raw):
        n, r = self.n, self.robot
        order = self.track[self.k, np.minimum(self.t + 1, self.track.shape[1] - 1)]
        action = self.eyes.act(raw)
        order[:, self.fix] += np.radians(action)
        order = np.clip(order, self.low, self.high)            # la Raspberry nunca manda un giro en el que chocan piezas
        if self.realism["pwm"]:                                # cada servo cae en su propia rejilla de pulsos
            order = (np.round(order / PWM + r["phase"]) - r["phase"]) * PWM
        order = order + r["zero"]
        # con mucha corriente cae el voltaje (y el regulador la limita): todos los servos pierden par a la vez
        amps = r["base"][:, 0] + STALL * (np.abs(self.force) / r["force"]).sum(-1)
        volt = np.minimum(1 - r["ohm"][:, 0] * amps / VOLT, r["amp"][:, 0] / amps.clip(1e-6)).clip(0.3, 1)
        self.volt = 0.5 * self.volt + 0.5 * volt                # condensadores: no cae de golpe
        self.limit[:, :, 0], self.limit[:, :, 1] = -r["force"] * self.volt[:, None], r["force"] * self.volt[:, None]
        self.sent = np.roll(self.sent, 1, axis=1)
        self.sent[:, 0] = order
        gyro, accel = np.zeros((n, 3)), np.zeros((n, 3))
        for s in range(SUB):
            # cada servo obedece la orden que le llego hace "delay" pasos, y no nota errores menores que su holgura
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
            hit = self.rng.random(n) < pi.DT / 3               # un empujoncito cada 3 s de media
            self.qvel[hit, :2] += self.rng.uniform(-1, 1, (hit.sum(), 2)) * self.realism["push"]
        self.sense(gyro, accel)
        return self._score(action)

    @property
    def R(self):
        return self.xmat[:, self.torso].reshape(-1, 3, 3)

    def _score(self, action):
        n, ref = self.n, (self.k, self.t)
        up = self.R[:, 2]                                      # "arriba" real visto desde el torso
        sole = self.site[:, self.sole]
        flat = self.sitemat[:, self.sole].reshape(n, 2, 3, 3)
        self.force_z = np.stack([np.linalg.norm(self.sensors[:, self.adr[s]:self.adr[s] + 3], axis=-1) for s in ("left_force", "right_force")], -1)
        self.load = self.force_z / self.weight
        touch = self.force_z > 0.05 * self.weight
        self.height = self.xpos[:, self.torso, 2] - sole[..., 2].min(-1)

        # centro de masas respecto a la suela (o al segmento entre las dos), con 60 % del tamano de la suela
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
        self.terms = dict(
            posture=np.exp(-(angle / 0.20) ** 2),
            balance=np.exp(-(outside / 0.012) ** 2),
            steady=np.exp(-((self.qvel[:, 3:5] / 1.5) ** 2).sum(-1)),
            height=np.exp(-((self.height - self.height_ref[ref]) / 0.015) ** 2),
            stepping=1 - np.abs(self.load / self.load.sum(-1, keepdims=True).clip(0.1) - self.load_ref[ref]).mean(-1),
            style=np.exp(-(now ** 2).mean(-1) / 0.15),
            jerk=((now - last) ** 2).sum(-1) * 2 + ((now - 2 * last + older) ** 2).sum(-1),
            slip=np.clip((move * touch).sum(-1) / 0.1, 0, 3),
            effort=(effort ** 2).mean(-1),
            impact=np.clip(self.load.sum(-1) - 1.6, 0, 3))
        self.prev[:, 1], self.prev[:, 0] = last, now
        self.last_sole[:] = sole
        reward = sum(WEIGHTS[key] * value for key, value in self.terms.items())
        fell = (angle > np.radians(50)) | (self.height < 0.55 * self.height_ref[ref]) | ~np.isfinite(reward)
        reward = np.where(fell, FALL, np.nan_to_num(reward))
        done = self.t >= self.length[self.k] - 1
        return reward, fell, done & ~fell
