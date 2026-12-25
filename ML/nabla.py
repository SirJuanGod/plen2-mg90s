"""
Entrena la red con el algoritmo de NablaPO (arXiv 2611.39503) y los gradientes de NablaEngine, en PyTorch.

    python ML/nabla.py --minutos 20 --name nabla     guarda ML/runs/<name>/last.npz (no toca src/pi/policy.npz)

Se prepara con ML/nabla_setup.sh y se lanza con ~/.venvs/plen2-nabla/bin/nabla: ver README.md.
"""
import argparse
import csv
import os
import shutil
import subprocess
import time
from pathlib import Path

import mujoco
import numpy as np
import torch
from env import APART, EXCLUDED, FALL, GHOST, HOLD, LATE, PACE, PWM, RANDOM, STALL, STEP, SUB, TRUE, VOLT, WEIGHTS, Env, build, clearance, ghost_score, outline, pi, plen, turn
from nablaengine import torch_ffi
from nablaengine.params import PhysicsParams
from torch import nn

GAMMA, LAMBDA = 0.985, 0.95
CLIP = 3.0                                                     # recorte por robot: veces la mediana del lote
DEV = "cuda"
FIELDS = ("foot_solref", "dof_damping", "dof_armature", "torso_mass")
tensor = lambda x, dtype=torch.float32: torch.as_tensor(np.asarray(x), dtype=dtype, device=DEV)


def engine_model():
    """El robot de env.py, con la suela como caja y solo los contactos pie-suelo, en pares explicitos."""
    made, real = {}, mujoco.MjSpec.from_file

    def keep(path):
        made["spec"] = real(path)
        return made["spec"]

    mujoco.MjSpec.from_file = staticmethod(keep)
    try:
        full = build()
    finally:
        mujoco.MjSpec.from_file = staticmethod(real)
    spec = made["spec"]
    for body in spec.bodies[1:]:
        i = full.body(body.name).id
        body.explicitinertial, body.mass, body.ipos = True, full.body_mass[i], full.body_ipos[i]
        body.iquat, body.inertia = full.body_iquat[i], full.body_inertia[i]
    for sensor in list(spec.sensors):
        spec.delete(sensor)
    feet = [f"{s}_foot_roll/foot_{s}" for s in ("left", "right")]
    for geom in list(spec.geoms):
        geom.contype = geom.conaffinity = 0
        if geom.name not in ("floor", *feet):
            spec.delete(geom)
    for name in feet:
        i, geom, R = full.geom(name).id, spec.geom(name), np.zeros(9)
        mesh = full.mesh(full.geom_dataid[i])
        mujoco.mju_quat2Mat(R, full.geom_quat[i])
        points = full.mesh_vert[mesh.vertadr[0]:mesh.vertadr[0] + mesh.vertnum[0]] @ R.reshape(3, 3).T + full.geom_pos[i]
        geom.type, geom.meshname, geom.quat = mujoco.mjtGeom.mjGEOM_BOX, "", [1, 0, 0, 0]
        geom.pos, geom.size = (points.min(0) + points.max(0)) / 2, np.ptp(points, 0) / 2
        spec.add_pair(name=name.split("/")[1], geomname1="floor", geomname2=name, condim=4, friction=[.8, .8, .005, .0001, .0001])
    for mesh in list(spec.meshes):
        spec.delete(mesh)
    for actuator in spec.actuators:                            # el par lo limita Plant.step, distinto en cada robot
        actuator.forcerange = [-100, 100]
    spec.option.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL         # con el eliptico el motor no deja variar cada robot
    return full, spec.compile()


def rotate(q, v):
    w, u = q[..., :1], q[..., 1:]
    c = 2 * torch.cross(u, v.expand_as(u), dim=-1)
    return v + w * c + torch.cross(u, c, dim=-1)


def product(a, b):
    w, x, y, z = a.unbind(-1)
    p, q, r, s = b.unbind(-1)
    return torch.stack([w * p - x * q - y * r - z * s, w * q + x * p + y * s - z * r,
                        w * r - x * s + y * p + z * q, w * s + x * r - y * q + z * p], -1)


class straight(torch.autograd.Function):
    """Hacia adelante usa `value`; hacia atras deja pasar el gradiente (redondeo del PWM y holgura)."""

    @staticmethod
    def forward(ctx, x, value):
        return value.clone()

    @staticmethod
    def backward(ctx, g):
        return g, None


class clip_rows(torch.autograd.Function):
    """Identidad cuyo gradiente se recorta, por robot, a CLIP veces la mediana del lote."""

    @staticmethod
    def forward(ctx, q, v):
        return q.clone(), v.clone()

    @staticmethod
    def backward(ctx, gq, gv):
        g = clipped(torch.cat([gq, gv], -1))
        return g[:, :gq.shape[1]], g[:, gq.shape[1]:]


def clipped(g):
    g = torch.where(torch.isfinite(g).all(-1, keepdim=True), g, 0)
    size = g.norm(dim=-1, keepdim=True)
    live = size[size > 0]
    return g if len(live) == 0 else g * (CLIP * live.median() / size.clamp_min(1e-20)).clamp(max=1)


class Curriculum:
    """Empieza con las coreografias faciles y abre mas cuando domina las abiertas o cuando se acaba su plazo."""

    def __init__(self, plant, minutes, first=14, group=7, goal=0.85):
        n = len(plant.slots)
        self.plant, self.group, self.goal = plant, group, goal
        self.falls, self.steps = torch.zeros(n, device=DEV), torch.zeros(n, device=DEV)
        plant.odds = np.full(n, 1 / n)
        plant.reset(torch.ones(plant.n, dtype=torch.bool, device=DEV))
        with torch.no_grad():                                  # dificultad: cuanto se cae sin ninguna correccion
            for _ in range(400):
                k, broken = plant.k, plant.step(torch.zeros(plant.n, 12, device=DEV))
                fell = plant.fallen(broken)
                self.count(k[None], fell[None].float(), torch.ones(1, plant.n, device=DEV))
                plant.reset(fell | (plant.t >= plant.length[plant.k] - 1))
        self.order = np.argsort(-self.finish())
        self.open, self.wait, self.last = first, 0.6 * minutes / max(1, np.ceil((n - first) / group)), 0.0
        self.falls[:], self.steps[:] = 0, 0
        self.spread()
        plant.reset(torch.ones(plant.n, dtype=torch.bool, device=DEV))

    def count(self, k, fell, alive):
        self.falls.index_add_(0, k.flatten(), (fell * alive).flatten())
        self.steps.index_add_(0, k.flatten(), alive.flatten())

    def finish(self):
        """Probabilidad de terminar cada coreografia de pie, segun las caidas por paso recientes."""
        rate = (self.falls + 0.5) / (self.steps + 500)
        return torch.exp(-rate * self.plant.length).cpu().numpy().astype(float)

    def spread(self):
        """Mitad de los robots por igual entre las abiertas; la otra mitad, a las que peor salen."""
        ids = self.order[:self.open]
        hard = np.clip(1 - self.finish()[ids], 0.02, None)
        for _ in range(50):
            hard = np.minimum(hard / hard.sum(), 0.10)
        self.plant.odds = np.zeros(len(self.order))
        self.plant.odds[ids] = 0.5 / len(ids) + 0.5 * hard / hard.sum()
        self.plant.odds /= self.plant.odds.sum()

    def update(self, spent):
        done, seen = self.finish()[self.order[:self.open]], self.steps[self.order[:self.open]].min()
        self.falls *= 0.97
        self.steps *= 0.97
        ready = done.mean() > self.goal and seen > 1500 and spent - self.last > 0.5
        if self.open < len(self.order) and (ready or spent - self.last > self.wait):
            new = self.order[self.open:self.open + self.group]
            self.open, self.last = min(self.open + self.group, len(self.order)), spent
            print(f"curriculo {spent:.1f} min: {'dominadas' if ready else 'por plazo'} ({done.mean():.0%}), abre {' '.join(self.plant.slots[i] for i in new)}"
                  f" -> {self.open} de {len(self.order)}", flush=True)
        self.spread()
        return done.mean()


class Judge:
    """Valida en el simulador original, en otro proceso, y avisa cuando deja de mejorar.

    Las redes de antes de abrir todas las coreografias no compiten con las de despues: no practicaron las dificiles."""

    def __init__(self, out, patience):
        self.out, self.patience, self.best, self.stale, self.job, self.complete = out, patience, -1.0, 0, None, False

    def ask(self, actor, minute, complete=True):
        if self.job is None:
            actor.export(self.out / "prueba.npz")
            root = Path(__file__).parent
            env = {**os.environ, "PLEN_FISICA": "cpu"}
            self.job = minute, complete, subprocess.Popen([Path.home() / ".venvs/plen2/bin/python", root / "evaluate.py", "--validar", self.out / "prueba.npz"],
                                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)

    def answer(self, wait=False):
        if self.job is None or (self.job[2].poll() is None and not wait):
            return False
        minute, complete, job = self.job
        text, error = job.communicate()
        self.job = None
        if job.returncode:
            raise RuntimeError(error[-2000:])
        valid = float(text.split()[-1])
        if complete and not self.complete:                     # primera red que ya practica todas: la marca empieza de cero
            self.best, self.stale, self.complete = -1.0, 0, True
        if valid > self.best:
            self.best, self.stale = valid, 0
            shutil.copy(self.out / "prueba.npz", self.out / "best.npz")
        elif complete:
            self.stale += 1
        print(f"validacion {minute:.1f} min: nota {valid:.1%} (mejor {self.best:.1%}, sin mejorar {self.stale})", flush=True)
        return 0 < self.patience <= self.stale


class Plant:
    """env.Env en PyTorch y derivable. Omite la fuerza del choque entre pies (la recompensa si lo castiga) y el error de masa por pieza."""

    def __init__(self, n, slots, seed, fall=FALL, style=WEIGHTS["style"]):
        self.odds = None
        self.fall, self.weights = fall, WEIGHTS | {"style": style}
        full, self.m = engine_model()
        ref = Env.__new__(Env)                                 # solo las tablas de referencia, sin simulador
        ref.model, ref.joints = full, [full.actuator(i).name for i in range(full.nu)]
        ref.qadr = np.array([full.joint(j).qposadr[0] for j in ref.joints])
        ref.sole = [full.site(f"{s}_sole").id for s in ("left", "right")]
        ref._points()
        ref._choreographies(slots)
        assert (ref.qadr == np.arange(7, 25)).all()
        m, self.n, self.rng, self.joints, self.slots = full, n, np.random.default_rng(seed), ref.joints, ref.slots
        self.params = PhysicsParams(FIELDS)
        torch_ffi.init(model=self.m, foot_pairs=[0, 1], com_body="torso", params=self.params)
        self.layout = self.params.layout(m.nv)
        self.track, self.length, self.up_ref, self.height_ref = map(tensor, (ref.track, ref.length, ref.up_ref, ref.height_ref))
        self.length, self.rate = self.length.long(), tensor(ref.rate)
        self.ghost, self.ghost_foot = tensor(ref.ghost), tensor(ref.ghost_foot, torch.long)
        self.ghost_body, self.ghost_at = [int(b) for b in ref.ghost_body], tensor(ref.ghost_at)
        self.shape = tuple(map(tensor, outline(full)))
        self.low, self.high = tensor(ref.low), tensor(ref.high)
        self.fix = torch.tensor([ref.joints.index(j) for j in pi.CORRECTED], device=DEV)
        self.max_fix, self.top, self.kp = tensor(np.radians(pi.MAX_FIX)), m.actuator_forcerange[0, 1], float(self.m.actuator_gainprm[0, 0])
        self.parent, self.torso = m.body_parentid, m.body("torso").id
        self.pos, self.quat = tensor(m.body_pos), tensor(m.body_quat)
        self.axis, self.ipos, self.mass = tensor(m.jnt_axis), tensor(m.body_ipos), tensor(m.body_mass)
        self.sole_body = [m.site_bodyid[s] for s in ref.sole]
        self.sole_pos = tensor(m.site_pos[ref.sole])
        imu = m.site("imu").id
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, m.site_quat[imu])
        self.imu_pos, self.imu_rot = tensor(m.site_pos[imu]), tensor(R.reshape(3, 3))
        self.sensor = tensor(pi.SENSOR_TO_ROBOT)
        zeros = lambda *shape, dtype=torch.float32: torch.zeros((n, *shape), device=DEV, dtype=dtype)
        self.k, self.t = zeros(dtype=torch.long), zeros(dtype=torch.long)
        self.q, self.v, self.warm = zeros(m.nq), zeros(m.nv), zeros(m.nv)
        self.sent, self.act, self.old = zeros(8, m.nu), zeros(12), zeros(12)
        self.volt, self.force, self.up = zeros() + 1, zeros(m.nu), zeros(3)
        self.imu, self.acts, self.sole = zeros(pi.HISTORY, 6), zeros(pi.HISTORY, 12), zeros(2, 3)
        self.robot = {}
        self.reset(torch.ones(n, dtype=torch.bool, device=DEV))

    def reset(self, mask):
        ids = mask.nonzero()[:, 0]
        c, g, r = len(ids), self.rng, RANDOM
        if c == 0:
            return
        nu, m = self.m.nu, self.m
        one = lambda key, *shape: g.uniform(*r[key], size=(c, *shape))
        force = self.top * one("torque", nu)
        damping, armature = np.zeros((c, m.nv)), np.tile(m.dof_armature, (c, 1))
        damping[:, 6:] = force / one("speed", nu)
        armature[:, 6:] *= one("armature", nu)
        mass, mu = one("mass", 1), one("friction", 1)
        com = g.uniform(-1, 1, (c, 3)) * r["com"]
        pack = self.params.pack(m.nv, foot_solref=np.hstack([one("floor", 1), np.ones((c, 1))]), dof_damping=damping,
                                dof_armature=armature, torso_mass=mass * m.body_mass[self.torso])
        new = {"limit": force, "stiff": one("stiffness", nu), "lash": one("lash", nu) / 2, "mass": mass, "mu": mu, "com": com,
               "delay": np.rint(one("delay", nu) / STEP), "zero": g.uniform(-1, 1, (c, nu)) * r["zero"],
               "mount": turn(g.uniform(-1, 1, (c, 3)) * r["mount"]), "gyro_bias": g.normal(size=(c, 3)) * r["gyro_bias"],
               "accel_bias": g.normal(size=(c, 3)) * r["accel_bias"], "ohm": one("supply", 1), "amp": one("current", 1),
               "base": one("load", 1), "phase": g.random((c, nu)), "row": np.hstack([com, pack]),
               "speed": force / damping[:, 6:]}
        for key, value in new.items():
            self.robot.setdefault(key, torch.zeros((self.n, *value.shape[1:]), device=DEV))[ids] = tensor(value)
        k = tensor(g.choice(len(self.slots), c, p=self.odds), torch.long)
        start = tensor(np.where(g.random(c) < 0.5, 0, g.random(c)))
        t = (start * (self.length[k] - 60)).long().clamp_min(0)
        pose, up = self.track[k, t] + self.robot["zero"][ids], self.up_ref[k, t]
        half = torch.stack([1 + up[:, 2], up[:, 1], -up[:, 0], torch.zeros(c, device=DEV)], -1)     # lleva up a la vertical
        self.k[ids], self.t[ids] = k, t
        root = torch.stack([torch.zeros(c, device=DEV)] * 2 + [self.height_ref[k, t] + 0.004], -1)
        self.q[ids] = torch.cat([root, half / half.norm(dim=-1, keepdim=True), pose], -1)
        for x in (self.v, self.warm, self.act, self.old, self.acts, self.force, self.imu):
            x[ids] = 0
        self.sent[ids], self.volt[ids], self.up[ids] = pose[:, None], 1, up
        self.imu[ids, :, :3] = up[:, None]
        self.sole[ids] = self.body(self.q[ids])[1]

    def body(self, q):
        """Cinematica directa: orientacion del torso (arriba, en su propio marco), suelas y centro de masas."""
        lead = q.shape[:-1]
        P, Q = [None, q[..., :3]], [None, q[..., 3:7] / q[..., 3:7].norm(dim=-1, keepdim=True)]
        for b in range(2, len(self.parent)):
            p, a = self.parent[b], q[..., b + 5, None] / 2
            turnq = torch.cat([a.cos(), a.sin() * self.axis[b - 1]], -1)
            P.append(P[p] + rotate(Q[p], self.pos[b].expand(*lead, 3)))
            Q.append(product(product(Q[p], self.quat[b].expand(*lead, 4)), turnq))
        inv = Q[1] * tensor([1, -1, -1, -1])
        up = rotate(inv, tensor([0, 0, 1.]).expand(*lead, 3))
        sole = torch.stack([P[b] + rotate(Q[b], self.sole_pos[i].expand(*lead, 3)) for i, b in enumerate(self.sole_body)], -2)
        ahead = torch.stack([rotate(Q[b], tensor([1., 0, 0]).expand(*lead, 3)) for b in self.sole_body], -2)
        shift = [self.ipos[b].expand(*lead, 3) + (self.robot["com"] if b == self.torso else 0) for b in range(1, len(P))] \
            if self.robot and lead[-1] == self.n else [self.ipos[b].expand(*lead, 3) for b in range(1, len(P))]
        mass = [self.mass[b] * (self.robot["mass"] if b == self.torso and self.robot and lead[-1] == self.n else 1) for b in range(1, len(P))]
        com = sum(w * (P[b + 1] + rotate(Q[b + 1], s)) for b, (w, s) in enumerate(zip(mass, shift))) / sum(mass)
        spots = torch.stack([P[b] + rotate(Q[b], self.ghost_at[i].expand(*lead, 3)) for i, b in enumerate(self.ghost_body)], -2)
        return up, sole, ahead, com, inv, torch.cat([spots, sole], -2), rotate(Q[1], tensor([1., 0, 0]).expand(*lead, 3)), \
            torch.stack([torch.stack([rotate(Q[b], e.expand(*lead, 3)) for e in torch.eye(3, device=DEV)], -1) for b in self.sole_body], -3)

    def observe(self):
        ahead = self.track[self.k[:, None], self.t[:, None] + torch.tensor(pi.PREVIEW, device=DEV)]
        return torch.cat([self.imu.flatten(1), self.acts.flatten(1), ahead.flatten(1),
                          (self.imu[:, -1, :3] - self.up_ref[self.k, self.t]) * 3], -1)

    def step(self, raw):
        r, m = self.robot, self.m
        self.old, self.act = self.act, pi.SMOOTH * self.act + (1 - pi.SMOOTH) * raw.clamp(-1, 1)
        order = self.track[self.k, self.t + 1].index_add(1, self.fix, self.act * self.max_fix)
        order = order.clamp(self.low, self.high)
        order = straight.apply(order, ((order / PWM + r["phase"]).round() - r["phase"]) * PWM) + r["zero"]
        with torch.no_grad():
            amps = r["base"][:, 0] + STALL * (self.force.abs() / r["limit"]).sum(-1)
            volt = torch.minimum(1 - r["ohm"][:, 0] * amps / VOLT, r["amp"][:, 0] / amps.clamp_min(1e-6)).clamp(0.3, 1)
            self.volt = 0.5 * self.volt + 0.5 * volt
            limit = r["limit"] * self.volt[:, None]
        self.sent = torch.cat([order[:, None], self.sent[:, :-1]], 1)
        q, v, warm = self.q, self.v, self.warm
        gyro, accel = 0, 0
        for s in range(SUB):
            age = torch.div(r["delay"] - s + SUB - 1, SUB, rounding_mode="floor").clamp(0, 7).long()
            error = self.sent.gather(1, age[:, None])[:, 0] - q[:, 7:]
            slack = straight.apply(error, error.sign() * (error.abs() - r["lash"]).clamp_min(0))
            force = torch.maximum(torch.minimum(r["stiff"] * slack, limit), -limit)
            before = v.detach(), q.detach()
            q, v, warm = torch_ffi.step(q.contiguous(), v.contiguous(), warm.detach(), (q[:, 7:] + force / self.kp).contiguous(),
                                        r["mu"][:, 0].contiguous(), r["row"], iterations=8, substeps=1)
            with torch.no_grad():
                gyro = gyro + before[0][:, 3:6] / SUB
                inv = before[1][:, 3:7] * tensor([1, -1, -1, -1])
                point = lambda v, q: v[:, :3] + rotate(q[:, 3:7], torch.cross(v[:, 3:6], self.imu_pos.expand(self.n, 3), dim=-1))
                accel = accel + rotate(inv, (point(v, q) - point(*before)) / STEP + tensor([0, 0, pi.G])) / SUB
        self.force = force.detach()
        self.t = (self.t + 1).clamp(max=self.length.max() - 1)
        with torch.no_grad():
            broken = ~(torch.isfinite(q).all(-1) & torch.isfinite(v).all(-1) & (v.abs().amax(-1) < 200))
            hit = (torch.rand(self.n, 1, device=DEV) < pi.DT / 3) * (torch.rand(self.n, 2, device=DEV) * 2 - 1) * RANDOM["push"]
        q, v = torch.where(broken[:, None], self.q.detach(), q), torch.where(broken[:, None], 0, v)
        v = torch.cat([v[:, :2] + hit, v[:, 2:]], -1)
        self.q, self.v = clip_rows.apply(q, v) if q.requires_grad else (q, v)
        self.warm = torch.where(broken[:, None], 0, warm.detach())
        self.sense(torch.where(broken[:, None], 0, gyro), torch.where(broken[:, None], 0, accel))
        return broken

    @torch.no_grad()
    def fallen(self, broken):
        up, sole = self.body(self.q)[:2]
        height, ref = self.q[:, 2] - sole[..., 2].amin(-1), (self.k, (self.t - LATE).clamp_min(0))
        return ((up * self.up_ref[ref]).sum(-1) < np.cos(np.radians(50))) | (height < 0.55 * self.height_ref[ref]) | broken

    @torch.no_grad()
    def sense(self, gyro, accel):
        r, noise = self.robot, lambda key: torch.randn(self.n, 3, device=DEV) * RANDOM[key]
        read = lambda x, bias, key: torch.einsum("nij,nj->ni", r["mount"], x @ self.imu_rot) + bias + noise(key)
        gyro = read(gyro, r["gyro_bias"], "gyro_noise").clamp(-8.7, 8.7) @ self.sensor.T
        accel = read(accel, r["accel_bias"], "accel_noise").clamp(-39, 39) @ self.sensor.T
        up = self.up - torch.cross(gyro, self.up, dim=-1) * pi.DT
        size = accel.norm(dim=-1, keepdim=True)
        up = up + 0.6 * pi.DT * torch.exp(-((size / pi.G - 1) / 0.15) ** 2) * (accel / size.clamp_min(1e-6) - up)
        self.up = up / up.norm(dim=-1, keepdim=True)
        self.imu = torch.cat([self.imu[:, 1:], torch.cat([self.up, (gyro * 0.25).clamp(-3, 3)], -1)[:, None]], 1)
        self.acts = torch.cat([self.acts[:, 1:], self.act.detach()[:, None]], 1)

    def score(self, q, v, act, last, older, k, t, sole0, broken):
        """Recompensa de env.Env._score sin los terminos de fuerza de contacto, y la entrada del critico."""
        r = self.robot
        up, sole, ahead, com, inv, spots, nose, flat = self.body(q)
        self.gap = clearance(sole, flat, self.shape, torch)
        late = (t - LATE).clamp_min(0)
        ref_up, ref_height = self.up_ref[k, late], self.height_ref[k, late]
        miss = (q[..., 7 + self.fix] - self.track[k, late][..., self.fix]).square().mean(-1)
        height = q[..., 2] - sole[..., 2].amin(-1)
        touch = (sole[..., 2] < 0.004).float().detach()
        a, b = sole[..., 0, :2], sole[..., 1, :2]
        w = (((com[..., :2] - a) * (b - a)).sum(-1) / ((b - a) ** 2).sum(-1).clamp_min(1e-9)).clamp(0, 1)
        w = torch.where(touch.amin(-1) > 0, w, 1 - touch[..., 0])
        front = torch.where((w > 0.5)[..., None], ahead[..., 1, :2], ahead[..., 0, :2])
        front = front / front.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        d = com[..., :2] - (a + w[..., None] * (b - a))
        off = torch.stack([(d * front).sum(-1), d[..., 1] * front[..., 0] - d[..., 0] * front[..., 1]], -1)
        outside = (off.abs() - 0.6 * tensor([0.042, 0.021])).clamp_min(0)
        tilt2 = 2 * (1 - (up * ref_up).sum(-1)).clamp_min(0)   # angulo al cuadrado, derivable en cero
        move = (sole - torch.cat([sole0[None], sole[:-1].detach()]))[..., :2].square().sum(-1).add(1e-12).sqrt() / pi.DT
        spots = spots - sole.gather(-2, self.ghost_foot[k, late][..., None, None].expand(*k.shape, 1, 3))
        c, s = (nose[..., :2] / nose[..., :2].norm(dim=-1, keepdim=True).clamp_min(1e-6)).unsqueeze(-2).unbind(-1)
        spots = torch.stack([spots[..., 0] * c + spots[..., 1] * s, spots[..., 1] * c - spots[..., 0] * s, spots[..., 2]], -1)
        self.error = (spots - self.ghost[k, late]).square().sum(-1).add(1e-12).sqrt()
        terms = {"ghost": ghost_score(self.error, torch), "posture": torch.exp(-tilt2 / 0.04), "balance": torch.exp(-outside.square().sum(-1) / 0.012 ** 2),
                 "steady": torch.exp(-(v[..., 3:5] / 1.5).square().sum(-1)),
                 "height": torch.exp(-((height - ref_height) / 0.015) ** 2), "style": torch.exp(-act.square().mean(-1) / 0.15),
                 "jerk": (act - last).square().sum(-1) * 2 + (act - 2 * last + older).square().sum(-1),
                 "slip": (move * touch).sum(-1).div(0.1).clamp(0, 3), "feet": (1 - self.gap / APART).clamp(0, 3),
                 "legs": torch.exp(-miss / TRUE ** 2),
                 "pace": torch.exp(-(v[..., 6 + self.fix] - self.rate[k, late][..., self.fix]).square().mean(-1) / PACE ** 2)}
        fell = (tilt2 > 2 * (1 - np.cos(np.radians(50)))) | (height < 0.55 * ref_height) | broken
        reward = torch.where(fell, self.fall, sum(self.weights[key] * x for key, x in terms.items())) / 5
        full = lambda x: x.expand(len(q), *x.shape)
        feet = torch.stack([self.track[k, t + p] - self.track[k, t] for p in pi.PREVIEW[1:]], -2).flatten(-2)
        state = torch.cat([up, rotate(inv, v[..., :3]) * 3, v[..., 3:6] * 0.3, off * 30, touch, (q[..., 7:] - self.track[k, t]) * 5,
                           v[..., 6:] * 0.1, (height - ref_height)[..., None] * 50, (up - ref_up) * 3, act, last, feet * 2,
                           self.track[k, t], ((self.length[k] - t) / 300)[..., None], full(r["speed"] / 6 - 1),
                           full(r["limit"] / self.top - 1), full(r["mass"] * 5 - 5), full(r["com"] * 100), full(r["mu"]),
                           full(r["zero"] * 20)], -1).clamp(-10, 10)
        return reward, fell, terms, state, sole


def mlp(*sizes, act=nn.ELU):
    layers = [x for a, b in zip(sizes, sizes[1:]) for x in (nn.Linear(a, b), act())]
    return nn.Sequential(*layers[:-1]).to(DEV)


class Actor(nn.Module):
    def __init__(self, relu=False, sizes=(256, 128)):
        super().__init__()
        self.relu = relu
        self.net = mlp(pi.OBS_SIZE, *sizes, len(pi.CORRECTED), act=nn.ReLU if relu else nn.ELU)
        self.net[-1].weight.data *= 0.01
        self.register_buffer("mean", torch.zeros(pi.OBS_SIZE, device=DEV))
        self.register_buffer("var", torch.ones(pi.OBS_SIZE, device=DEV))
        self.seen = 0

    def learn_scale(self, x):
        if self.seen is None:
            return
        self.seen += 1
        rate = max(1 / self.seen, 0.002)
        var, mean = torch.var_mean(x, 0)
        self.var += rate * (var + (mean - self.mean) ** 2 * (1 - rate) - self.var)
        self.mean += rate * (mean - self.mean)

    def forward(self, x):
        return self.net(((x - self.mean) / (self.var.sqrt() + 0.01)).clamp(-5, 5))

    def load(self, path):
        data, linear = np.load(path), [x for x in self.net if isinstance(x, nn.Linear)]
        self.mean.copy_(tensor(data["mean"]))
        self.var.copy_(tensor(data["std"] - 0.01) ** 2)
        self.seen = None                                       # la escala de entrada queda fija
        for i, x in enumerate(linear):
            x.weight.data.copy_(tensor(data[f"w{i}"]))
            x.bias.data.copy_(tensor(data[f"b{i}"]))

    def export(self, path):
        linear = [x for x in self.net if isinstance(x, nn.Linear)]
        np.savez(path, **({"relu": True} if self.relu else {}), mean=self.mean.cpu().numpy(), std=(self.var.sqrt() + 0.01).cpu().numpy(),
                 **{f"w{i}": x.weight.detach().cpu().numpy() for i, x in enumerate(linear)},
                 **{f"b{i}": x.bias.detach().cpu().numpy() for i, x in enumerate(linear)})


def nablapo(minutes, envs=512, horizon=32, delta=0.1, noise=0.1, name="nabla", seed=0, fits=8, slots=None, desde=None, guardar=10, fall=FALL, style=WEIGHTS["style"],
            relu=False, curriculo=False, paciencia=0, validar=3, capas=(256, 128)):
    out = Path(__file__).parent / "runs" / name
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    slots = slots or [k for k in plen.motions() if k not in EXCLUDED]
    plant, actor, average = Plant(envs, slots, seed, fall, style), Actor(relu, capas), Actor(relu, capas)
    lessons, judge = Curriculum(plant, minutes) if curriculo else None, Judge(out, paciencia)
    asked = 0.0
    if desde:
        actor.load(desde)
        average.load(desde)
    warmup, saved = 60 if desde else 10, 0                    # ventanas en que solo aprende el critico
    critic = None
    actor_opt = torch.optim.AdamW(actor.net.parameters(), lr=1e-3)
    log = csv.writer((out / "log.csv").open("w", newline=""), lineterminator="\n")
    log.writerow(["ventana", "minutos", "recompensa", "caidas_por_min", "correccion", "coseno_critico", "error_mm"])
    start, total, falls, count, window = time.time(), 0.0, 0.0, 0, 0
    fix = gap = 0.0
    while (spent := (time.time() - start) / 60) < minutes:
        left = max(1 - spent / minutes, 0.0)
        rate = 0.1 + 0.9 * 0.5 * (1 - np.cos(np.pi * left))   # paso y aprendizaje bajan juntos hasta el 10 %
        for x in ("q", "v", "act", "old", "sent"):
            setattr(plant, x, getattr(plant, x).detach())
        obs, raws, seq, sole0 = [], [], [], plant.sole
        for _ in range(horizon):
            with torch.no_grad():
                x = plant.observe()
                mean = actor(x)
            raw = (mean + noise * rate * torch.randn_like(mean)).requires_grad_()
            older = plant.old
            broken = plant.step(raw)
            obs.append(x)
            raws.append(raw)
            seq.append((plant.q, plant.v, plant.act, plant.old, older, plant.k, plant.t, broken))
        q, v, act, last, older, k, t, broken = map(torch.stack, zip(*seq))
        reward, fell, terms, state, sole = plant.score(q, v, act, last, older, k, t, sole0, broken)
        over = (t >= plant.length[k] - 1) & ~fell
        ended = (fell | over).float()
        alive = torch.cat([torch.ones_like(ended[:1]), (1 - ended).cumprod(0)[:-1]])
        if critic is None:
            critic = mlp(state.shape[-1], 256, 256, 1)
            critic_opt = torch.optim.AdamW(critic.parameters(), lr=1e-3)
        value = lambda s: critic(s)[..., 0] * 20
        end = torch.zeros_like(ended)
        end[-1] = 1
        stop = ((end + over.float()) > 0).float() * (~fell).float()                     # aqui el critico estima lo que falta
        discount = GAMMA ** torch.arange(horizon, device=DEV)[:, None]
        goal = (alive * discount * (reward + GAMMA * stop * value(state))).sum()
        grads = torch.stack(torch.autograd.grad(goal, raws))
        with torch.no_grad():
            state, reward = state.detach(), reward.detach()
            v_next, target = value(state), torch.zeros_like(reward)
            ahead = v_next[-1]
            for i in range(horizon - 1, -1, -1):
                blend = torch.where((stop[i] > 0), v_next[i], (1 - LAMBDA) * v_next[i] + LAMBDA * ahead)
                target[i] = reward[i] + GAMMA * torch.where(fell[i], 0, blend)
                ahead = target[i]
            # target[i] es el valor del estado anterior a i: se ajusta sobre state[i - 1]
            use = (alive[1:] > 0).flatten()
            cs, ct = state[:-1].flatten(0, 1)[use], target[1:].flatten()[use]
            g = clipped((grads * (alive > 0)[..., None] / discount[..., None]).flatten(0, 1))
            good = (alive > 0).flatten() & (g.norm(dim=-1) > 0)
            g = g[good]
            xs, rs = torch.stack(obs).flatten(0, 1)[good], torch.stack(raws).flatten(0, 1)[good].detach()
            ys = (rs + delta * rate * g / g.square().mean().sqrt().clamp_min(1e-20)).clamp(-1, 1)
            actor.learn_scale(xs)
        for group in (*actor_opt.param_groups, *critic_opt.param_groups):
            group["lr"] = 1e-3 * rate
        batch = min(4096, len(xs))
        for _ in range(fits):
            i, j = torch.randint(len(xs), (batch,), device=DEV), torch.randint(len(cs), (batch,), device=DEV)
            for opt, net, loss in ((actor_opt, actor, (actor(xs[i]) - ys[i]).square().sum(-1).mean() if window >= warmup else None),
                                   (critic_opt, critic, ((value(cs[j]) - ct[j]) / 20).square().mean())):
                if loss is None:                               # las primeras ventanas solo aprende el critico
                    continue
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
        with torch.no_grad():
            keep = 0.99 if desde else min(0.99, (1 + window) / (10 + window))
            for a, b in zip(average.net.parameters(), actor.net.parameters()):
                a.lerp_(b, 1 - keep)
            average.mean.copy_(actor.mean)
            average.var.copy_(actor.var)
            plant.sole = sole[-1].detach()
            if lessons:
                lessons.count(k, fell.float(), alive)
                lessons.update(spent)
            plant.reset(((1 - ended).prod(0) == 0))
            total += float((reward * alive).sum() / alive.sum())
            gap += float((plant.error.detach().mean(-1) * alive).sum() / alive.sum()) * 1000
            falls += float((fell * alive).sum() / alive.sum()) * 60 / pi.DT
            fix += float(act.detach().abs().mean())
        window, count = window + 1, count + 1
        if window % 20 == 0:
            quality = float(torch.corrcoef(torch.stack([value(cs).detach(), ct]))[0, 1])
            row = [window, round((time.time() - start) / 60, 2), round(total / count, 3), round(falls / count, 1), round(fix / count, 3), round(quality, 3), round(gap / count, 2)]
            log.writerow(row)
            print("ventana {:5} {:6.2f} min  recompensa {:6.3f}  caidas/min {:5.1f}  correccion {:.2f}  critico {:.2f}  error {:.1f} mm".format(*row), flush=True)
            total, falls, fix, gap, count = 0.0, 0.0, 0.0, 0.0, 0
        if paciencia:
            complete = lessons is None or lessons.open == len(plant.slots)
            if judge.answer():
                print("parada temprana", flush=True)
                break
            if spent - asked > validar:
                judge.ask(average, spent, complete)
                asked = spent
        if spent // guardar > saved:
            saved = int(spent // guardar)
            average.export(out / f"min{saved * guardar}.npz")
    average.export(out / "last.npz")
    if paciencia:
        judge.answer(wait=True)
        judge.ask(average, (time.time() - start) / 60, lessons is None or lessons.open == len(plant.slots))
        judge.answer(wait=True)
        return out / "best.npz"
    return out / "last.npz"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--minutos", type=float, default=20)
    ap.add_argument("--envs", type=int, default=512)
    ap.add_argument("--horizonte", type=int, default=32)
    ap.add_argument("--delta", type=float, default=0.1, help="tamano del paso en unidades de accion")
    ap.add_argument("--ruido", type=float, default=0.1, help="exploracion, en unidades de accion")
    ap.add_argument("--caida", type=float, default=FALL, help="premio (negativo) al caerse")
    ap.add_argument("--estilo", type=float, default=WEIGHTS["style"], help="peso de corregir poco")
    ap.add_argument("--relu", action="store_true", help="ReLU en la red en vez de ELU")
    ap.add_argument("--curriculo", action="store_true", help="de las coreografias faciles a las dificiles")
    ap.add_argument("--paciencia", type=int, default=0, help="para tras tantas validaciones sin mejorar (0: no valida)")
    ap.add_argument("--capas", type=lambda x: tuple(map(int, x.split(","))), default=(256, 128), help="neuronas por capa, p. ej. 512,256")
    ap.add_argument("--desde", help="red .npz de la que partir")
    ap.add_argument("--name", default="nabla")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    print(nablapo(args.minutos, args.envs, args.horizonte, args.delta, args.ruido, args.name, args.seed, desde=args.desde, fall=args.caida, style=args.estilo,
                  relu=args.relu, curriculo=args.curriculo, paciencia=args.paciencia, capas=args.capas))
