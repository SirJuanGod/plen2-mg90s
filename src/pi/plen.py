"""Mueve PLEN2 con una Raspberry Pi 5 y la shield Freenove FNK0050 (16 servos) + 2 servos en su conector de sonar.

    python plen.py                        lista las coreografias
    python plen.py center                 servos en posicion neutra, para montar las piezas
    python plen.py test left_elbow_roll   mueve un servo 15 grados a cada lado
    python plen.py trim left_elbow_roll 3 corrige la posicion neutra de un servo, en grados (se guarda)
    python plen.py stand                  de pie, con la postura que compensa el peso de la espalda
    python plen.py 26                     reproduce la coreografia 26
    python plen.py relax                  suelta los servos
    python plen.py check                  revisa todas las coreografias sin mover nada (funciona en cualquier PC)

La OLED de la cabeza (src/pi/face.py) muestra ojos que reaccionan: segun la coreografia, mirando hacia donde se
inclina, preocupados si el IMU nota mucha inclinacion y mareados si se cae. Sin OLED o sin IMU todo sigue funcionando.

Preparacion, una sola vez: active I2C con raspi-config, anada a /boot/firmware/config.txt y reinicie:
    dtparam=i2c_arm_baudrate=400000
    dtoverlay=pwm-pio,gpio=27
    dtoverlay=pwm-pio,gpio=22
Ejecute con sudo (los pines 27 y 22 se manejan desde /sys/class/pwm).
"""
import atexit
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
TRIMS = HERE / "trims.json"

# --- Que servo va en cada puerto, de arriba abajo, en el mismo orden que las ranuras del peine de la mochila ---
ORDER = ["shoulder_roll", "elbow_roll", "thigh_yaw", "thigh_roll", "thigh_pitch", "knee_pitch", "foot_pitch", "foot_roll"]
# La fila de la derecha del robot tiene el puerto 7 arriba y el 0 abajo; la de la izquierda, el 8 arriba y el 15 abajo.
CHANNEL = {f"right_{j}": 7 - i for i, j in enumerate(ORDER)} | {f"left_{j}": 8 + i for i, j in enumerate(ORDER)}
GPIO = {"left_shoulder_pitch": 27, "right_shoulder_pitch": 22} # TRIG y ECHO del conector SONAR
JOINTS = [*CHANNEL, *GPIO]

# --- Servo MG90S: compruebelo con "test"; si gira al reves o no llega a 15 grados, cambie esto ---
US_PER_DEG = 10.5
DIRECTION = -1                 # en PLEN2, angulo positivo = pulso mas corto
LIMIT = 88                     # grados a cada lado del centro del servo
# Centro del recorrido de cada articulacion (lado izquierdo; el derecho es simetrico), para que quepa en el servo.
HOME = {"shoulder_roll": 45, "thigh_pitch": -15, "knee_pitch": 47, "foot_pitch": 30}

# --- Postura y ritmo que mejor funcionan en la simulacion con la Pi y la shield en la mochila ---
LEAN = {"thigh_pitch": -3, "foot_pitch": -15, "shoulder_roll": -12}   # lado izquierdo; el derecho es simetrico
SLOW = 1.5
STEP_MS = 32                   # igual que el firmware original (Motion.h)
LOOPS = 3                      # vueltas de las coreografias de bucle infinito
MIRROR = {"48": "47", "50": "4F"}                              # girar a la derecha = girar a la izquierda en espejo; el original se cae
# En la simulacion se cae, o un brazo o una pierna golpea la mochila. Solo con --force.
UNSAFE = set("05 0C 0E 11 12 15 17 18 19 1A 1C 28 2A 2B 2D 2E 30 4E 58 59".split())


def motions():
    files = sorted((HERE.parent / "motions").glob("*.json"))
    return {f.name[:2]: f for f in files if "Empty" not in f.name}


def mirrored(table, joint):
    side, name = joint.split("_", 1)
    return table.get(name, 0) * (1 if side == "left" else -1)


def targets(path, joints=JOINTS):
    """Angulos en grados cada 32 ms, interpolados como MotionController.cpp, con la postura ya corregida."""
    source = MIRROR.get(path.name[:2])
    motion = json.loads((motions()[source] if source else path).read_text(encoding="utf-8-sig"))
    frames = [(f["transition_time_ms"], {o["device"]: o["value"] / 10 for o in f["outputs"]}) for f in motion["frames"]]
    if source:
        swap = {"left": "right", "right": "left"}
        frames = [(ms, {swap[j.split("_")[0]] + j[j.index("_"):]: -v for j, v in pose.items()}) for ms, pose in frames]
    order = list(range(len(frames)))
    for code in motion.get("codes", []):
        if code["method"] == "loop":
            first, last, count = code["arguments"]
            cycle = list(range(first, last + 1))
            order = order[:last + 1] + cycle * (LOOPS - 1 if count == 255 else count) + order[last + 1:]
    lean = [mirrored(LEAN, j) for j in joints]
    pose = lean
    out = [pose]
    for i in order:
        ms, values = frames[i]
        goal = [values.get(j, 0) + k for j, k in zip(joints, lean)]
        n = max(1, round(ms * SLOW / STEP_MS))
        out += [[a + (b - a) * k / n for a, b in zip(pose, goal)] for k in range(1, n + 1)]
        pose = goal
    return out


def pulse(joint, angle, trims):
    """Pulso en microsegundos para un angulo de la articulacion."""
    servo = angle + mirrored(HOME, joint) + trims.get(joint, 0)
    return 1500 + DIRECTION * US_PER_DEG * max(-LIMIT, min(LIMIT, servo))


class Robot:
    """PCA9685 de la shield (I2C 0x40) y los dos PWM de la Pi 5."""

    def __init__(self):
        import smbus
        self.bus = smbus.SMBus(1)
        self.bus.write_byte_data(0x40, 0x00, 0x30)             # dormido, para poder cambiar la frecuencia
        self.bus.write_byte_data(0x40, 0xFE, 121)              # 50 Hz
        self.bus.write_byte_data(0x40, 0x00, 0x20)             # despierto, escritura en bloque
        time.sleep(0.005)
        self.pwm = {joint: self.find_pwm(gpio) for joint, gpio in GPIO.items()}
        self.trims = json.loads(TRIMS.read_text()) if TRIMS.exists() else {}
        self.face = self.tilt = None
        try:                                                   # la OLED y el IMU son opcionales
            import face
            self.face = face.Face()                            # su propio SMBus: compartir uno entre hilos mezcla direcciones
            atexit.register(self.face.close)
            self.tilt = face.Tilt(self.bus)
        except (OSError, ImportError) as error:
            print("cara o IMU no disponibles:", error)

    def feel(self, mood, look=(0.0, 0.0)):
        if self.face:
            self.face.mood = mood
            self.face.look(*look)

    @staticmethod
    def find_pwm(gpio):
        for chip in Path("/sys/class/pwm").glob("pwmchip*"):
            prop = chip / "device/of_node/gpios"
            if prop.exists() and int.from_bytes(prop.read_bytes()[4:8], "big") == gpio:
                if not (chip / "pwm0").exists():
                    (chip / "export").write_text("0")
                    time.sleep(0.1)
                (chip / "pwm0/period").write_text("20000000")
                return chip / "pwm0"
        sys.exit(f"Falta 'dtoverlay=pwm-pio,gpio={gpio}' en /boot/firmware/config.txt (y reiniciar)")

    def move(self, joint, angle):
        us = pulse(joint, angle, self.trims)
        if joint in CHANNEL:
            ticks = round(us * 4096 / 20000)
            self.bus.write_i2c_block_data(0x40, 0x06 + 4 * CHANNEL[joint], [0, 0, ticks & 0xFF, ticks >> 8])
        else:
            (self.pwm[joint] / "duty_cycle").write_text(str(round(us * 1000)))
            (self.pwm[joint] / "enable").write_text("1")

    def pose(self, angles, pause=0.0):
        for joint, angle in zip(JOINTS, angles):
            self.move(joint, angle)
            time.sleep(pause)                                  # de uno en uno, para no pedir toda la corriente a la vez

    def relax(self):
        self.feel("sleepy")
        for channel in range(16):
            self.bus.write_i2c_block_data(0x40, 0x06 + 4 * channel, [0, 0, 0, 0x10])
        for pwm in self.pwm.values():
            (pwm / "enable").write_text("0")

    def play(self, path):
        import face
        mood = face.mood_for(path.stem)
        steps = targets(path)
        self.feel("neutral")
        self.pose(steps[0], pause=0.08)
        time.sleep(1)
        start = time.monotonic()
        for i, angles in enumerate(steps):
            time.sleep(max(0, start + i * STEP_MS / 1000 - time.monotonic()))
            self.pose(angles)
            if self.face:
                self.face.look(*face.gaze_from(angles, JOINTS))
                if i % 4 == 0:                                 # el IMU cada 4 pasos: no hace falta mas para la cara
                    face.react(self.face, self.tilt, mood)
        self.feel("happy")
        time.sleep(1.5)


def check():
    assert sorted(CHANNEL.values()) == list(range(16)) and len(JOINTS) == 18
    clipped = {}
    for path in motions().values():
        steps = targets(path)
        for joint, *angles in zip(JOINTS, *steps):
            assert all(math.isfinite(a) and 500 <= pulse(joint, a, {}) <= 2500 for a in angles), (path.name, joint)
            over = max(abs(a + mirrored(HOME, joint)) for a in angles) - LIMIT
            if over > 0:
                clipped.setdefault(path.stem, []).append(f"{joint} {over:.0f} grados")
    for name, joints in clipped.items():
        print(f"recortada: {name}: {', '.join(joints)}")
    print(f"{len(motions())} coreografias revisadas; {len(motions()) - len(UNSAFE)} permitidas sin --force")


def main(args):
    force = "--force" in args
    args = [a for a in args if a != "--force"]
    if not args:
        for slot, path in motions().items():
            print(path.stem + ("   (no segura)" if slot in UNSAFE else ""))
        return
    command = args[0]
    if command == "check":
        return check()
    if command in ("test", "trim") and (len(args) < 2 or args[1] not in JOINTS):
        sys.exit("Indique un servo: " + ", ".join(JOINTS))
    if command == "trim":
        trims = json.loads(TRIMS.read_text()) if TRIMS.exists() else {}
        trims[args[1]] = float(args[2])
        TRIMS.write_text(json.dumps(trims, indent=1))
        return Robot().move(args[1], 0)
    if command not in ("center", "test", "stand", "relax"):
        slot = command.upper()
        if slot not in motions():
            sys.exit(f"No existe la coreografia {command}")
        if slot in UNSAFE and not force:
            sys.exit("En la simulacion se cae o se golpea. Sujete el robot y use --force si quiere probarla.")
        return Robot().play(motions()[slot])
    robot = Robot()
    if command == "center":
        robot.feel("neutral")
        robot.pose([0] * len(JOINTS), pause=0.15)
    elif command == "stand":
        robot.feel("neutral")
        robot.pose([mirrored(LEAN, j) for j in JOINTS], pause=0.08)
    elif command == "relax":
        robot.relax()
    else:
        robot.feel("surprised", (1 if args[1].startswith("left") else -1, 0.5))   # mira hacia el servo que se mueve
        for angle in (0, 15, -15, 0):
            robot.move(args[1], angle)
            time.sleep(0.8)


if __name__ == "__main__":
    main(sys.argv[1:])
