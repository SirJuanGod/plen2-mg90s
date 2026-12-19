import numpy as np

DT = 0.02
G = 9.81

# MPU6050 en la shield, dentro de la mochila: X del sensor = izquierda del robot, Y = ABAJO, Z = atras.
SENSOR_TO_ROBOT = np.array([[0, 0, -1], [1, 0, 0], [0, -1, 0]], float)

# Cambiar estas constantes obliga a reentrenar la red (ver README.md).
LEGS = ["thigh_yaw", "thigh_roll", "thigh_pitch", "knee_pitch", "foot_pitch", "foot_roll"]
CORRECTED = [f"{side}_{joint}" for side in ("left", "right") for joint in LEGS]
MAX_FIX = np.tile([6, 18, 20, 20, 20, 18], 2)
STOPS = {"thigh_roll": (-21, 90), "thigh_pitch": (-52, 90), "knee_pitch": (-110, 13.5), "foot_pitch": (-80, 80), "foot_roll": (-40, 24)}
SMOOTH = 0.5
PREVIEW = (0, 5, 12)
HISTORY = 6


class Tilt:

    def __init__(self, n, gain=0.6):
        self.up, self.gain = np.tile([0.0, 0.0, 1.0], (n, 1)), gain

    def reset(self, ids, accel):
        self.up[ids] = accel / np.linalg.norm(accel, axis=-1, keepdims=True).clip(1e-6)

    def update(self, gyro, accel):
        up = self.up - np.cross(gyro, self.up) * DT
        size = np.linalg.norm(accel, axis=-1, keepdims=True)
        trust = self.gain * DT * np.exp(-((size / G - 1) / 0.15) ** 2)
        up += trust * (accel / size.clip(1e-6) - up)
        self.up = up / np.linalg.norm(up, axis=-1, keepdims=True)
        return self.up


IMU_SIZES = {"vector": 6, "angles": 5, "imu": 8}


class Observer:

    def __init__(self, n, mode="vector"):
        assert mode in IMU_SIZES, mode
        self.mode = mode
        self.imu = np.zeros((n, HISTORY, IMU_SIZES[mode]))
        self.action = np.zeros((n, HISTORY, len(CORRECTED)))

    def tilt(self, up):
        if self.mode == "vector":
            return up
        s = up @ SENSOR_TO_ROBOT                                   # ejes del MPU6050: Y abajo, Z atras
        return np.stack([np.arctan2(s[..., 2], -s[..., 1]), np.arctan2(s[..., 0], -s[..., 1])], -1)

    def sample(self, up, gyro, accel):
        spin = gyro if self.mode == "vector" else gyro @ SENSOR_TO_ROBOT
        parts = [self.tilt(up), np.clip(spin * 0.25, -3, 3)]
        if self.mode == "imu":
            parts.append(np.clip(accel @ SENSOR_TO_ROBOT / G, -4, 4))
        return np.concatenate(parts, -1)

    def reset(self, ids, up):
        self.imu[ids] = self.sample(up, np.zeros_like(up), up * G)[:, None]
        self.action[ids] = 0

    def see(self, up, gyro, accel):
        self.imu = np.roll(self.imu, -1, axis=1)
        self.imu[:, -1] = self.sample(up, gyro, accel)

    def act(self, raw):
        new = SMOOTH * self.action[:, -1] + (1 - SMOOTH) * np.clip(raw, -1, 1)
        self.action = np.roll(self.action, -1, axis=1)
        self.action[:, -1] = new
        return new * MAX_FIX

    def observe(self, preview, up_ref):
        n = len(self.imu)
        ref = self.tilt(up_ref)
        return np.concatenate([self.imu.reshape(n, -1), self.action.reshape(n, -1), preview.reshape(n, -1),
                               (self.imu[:, -1, :ref.shape[-1]] - ref) * 3], -1)


class Network:

    def __init__(self, path):
        data = np.load(path)
        self.mean, self.std = data["mean"], data["std"]
        self.mode = str(data["mode"]) if "mode" in data.files else "vector"
        self.layers = [(np.ascontiguousarray(data[f"w{i}"].T), data[f"b{i}"])
                       for i in range(sum(k.startswith("w") for k in data.files))]

    def __call__(self, obs):
        x = np.clip((obs - self.mean) / self.std, -5, 5)
        for i, (w, b) in enumerate(self.layers):
            x = x @ w + b
            if i < len(self.layers) - 1:
                x = np.where(x > 0, x, np.exp(np.minimum(x, 0)) - 1)
        return x


def stops(joints):
    both = [(side, STOPS.get(name, (-90, 90))) for side, name in (j.split("_", 1) for j in joints)]
    return np.array([(lo, hi) if side == "left" else (-hi, -lo) for side, (lo, hi) in both], float).T


def resample(steps, step_s):
    steps = np.asarray(steps, float)
    t = np.arange(0, (len(steps) - 1) * step_s + 1e-9, DT) / step_s
    i = np.minimum(t.astype(int), len(steps) - 2)
    return steps[i] + (steps[i + 1] - steps[i]) * (t - i)[:, None]
