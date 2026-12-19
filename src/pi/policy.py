"""Politica que corrige las coreografias con el IMU. Lo usan igual la simulacion (rl/) y la Raspberry Pi: un solo codigo.

Todo funciona por lotes: los arrays tienen forma (robots, ...); en el robot real, robots = 1. Solo necesita numpy.
"""
import numpy as np

DT = 0.02                      # 50 Hz, como los pulsos de los servos
G = 9.81

# MPU6050 en la shield, dentro de la mochila: X del sensor = izquierda del robot, Y = ABAJO, Z = atras.
# De pie y quieto el sensor lee Y = -1 g. Compruebelo con "python plen.py imu".
SENSOR_TO_ROBOT = np.array([[0, 0, -1], [1, 0, 0], [0, -1, 0]], float)

# Articulaciones que corrige la red (grados maximos). Los brazos no se tocan: son el estilo de la coreografia.
LEGS = ["thigh_yaw", "thigh_roll", "thigh_pitch", "knee_pitch", "foot_pitch", "foot_roll"]
CORRECTED = [f"{side}_{joint}" for side in ("left", "right") for joint in LEGS]
MAX_FIX = np.tile([6, 18, 20, 20, 20, 18], 2)
# Grados (pierna izquierda) donde chocan las piezas impresas, con 1-2 de margen; la derecha lleva el signo cambiado
STOPS = {"thigh_roll": (-21, 90), "thigh_pitch": (-52, 90), "knee_pitch": (-110, 13.5), "foot_pitch": (-80, 80), "foot_roll": (-40, 24)}
SMOOTH = 0.5                   # filtro de la accion: 0 = sin filtro. Va dentro del entrenamiento
PREVIEW = (0, 5, 12)           # pasos de la coreografia que ve la red: ahora, +0.1 s y +0.24 s
HISTORY = 6                    # pasos de IMU y acciones que recuerda (0.12 s)
IMU_SIZE = 6
OBS_SIZE = HISTORY * (IMU_SIZE + len(CORRECTED)) + len(PREVIEW) * 18 + 3


class Tilt:
    """Direccion de "arriba" vista desde el robot: giroscopio corregido poco a poco con el acelerometro."""

    def __init__(self, n, gain=0.6):
        self.up, self.gain = np.tile([0.0, 0.0, 1.0], (n, 1)), gain

    def reset(self, ids, accel):
        self.up[ids] = accel / np.linalg.norm(accel, axis=-1, keepdims=True).clip(1e-6)

    def update(self, gyro, accel):
        """gyro en rad/s y accel en m/s2, ya en ejes del robot."""
        up = self.up - np.cross(gyro, self.up) * DT
        size = np.linalg.norm(accel, axis=-1, keepdims=True)
        trust = self.gain * DT * np.exp(-((size / G - 1) / 0.15) ** 2)      # en golpes y sacudidas manda el giroscopio
        up += trust * (accel / size.clip(1e-6) - up)
        self.up = up / np.linalg.norm(up, axis=-1, keepdims=True)
        return self.up


class Observer:
    """Guarda la memoria corta y arma la entrada de la red."""

    def __init__(self, n):
        self.imu = np.zeros((n, HISTORY, IMU_SIZE))
        self.action = np.zeros((n, HISTORY, len(CORRECTED)))

    def reset(self, ids, up):
        self.imu[ids] = np.concatenate([up, np.zeros_like(up)], -1)[:, None]
        self.action[ids] = 0

    def see(self, up, gyro):
        self.imu = np.roll(self.imu, -1, axis=1)
        self.imu[:, -1] = np.concatenate([up, np.clip(gyro * 0.25, -3, 3)], -1)

    def act(self, raw):
        """De la salida de la red a grados de correccion, con el filtro."""
        new = SMOOTH * self.action[:, -1] + (1 - SMOOTH) * np.clip(raw, -1, 1)
        self.action = np.roll(self.action, -1, axis=1)
        self.action[:, -1] = new
        return new * MAX_FIX

    def observe(self, preview, up_ref):
        """preview: coreografia en radianes, (robots, len(PREVIEW), 18). up_ref: inclinacion que deberia tener el torso."""
        n = len(self.imu)
        return np.concatenate([self.imu.reshape(n, -1), self.action.reshape(n, -1), preview.reshape(n, -1), (self.imu[:, -1, :3] - up_ref) * 3], -1)


class Network:
    """Perceptron guardado en .npz; calcula la media de la accion."""

    def __init__(self, path):
        data = np.load(path)
        self.mean, self.std = data["mean"], data["std"]
        self.layers = [(np.ascontiguousarray(data[f"w{i}"].T), data[f"b{i}"])
                       for i in range(sum(k.startswith("w") for k in data.files))]

    def __call__(self, obs):
        x = np.clip((obs - self.mean) / self.std, -5, 5)
        for i, (w, b) in enumerate(self.layers):
            x = x @ w + b
            if i < len(self.layers) - 1:
                x = np.where(x > 0, x, np.exp(np.minimum(x, 0)) - 1)        # ELU
        return x


def stops(joints):
    """Minimo y maximo en grados que se puede mandar a cada articulacion."""
    both = [(side, STOPS.get(name, (-90, 90))) for side, name in (j.split("_", 1) for j in joints)]
    return np.array([(lo, hi) if side == "left" else (-hi, -lo) for side, (lo, hi) in both], float).T


def resample(steps, step_s):
    """Pasa la coreografia (cada step_s segundos) a un paso por cada DT."""
    steps = np.asarray(steps, float)
    t = np.arange(0, (len(steps) - 1) * step_s + 1e-9, DT) / step_s
    i = np.minimum(t.astype(int), len(steps) - 2)
    return steps[i] + (steps[i + 1] - steps[i]) * (t - i)[:, None]
