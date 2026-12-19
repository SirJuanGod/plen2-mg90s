"""Prueba plen.py + face.py sin hardware: un smbus falso registra a que direccion escribe cada hilo.  python test_face.py"""
import struct
import sys
import tempfile
import types
from pathlib import Path

LOG, ACCEL = [], [0, -16384, 0]                         # de pie, el MPU6050 lee Y = -1 g


class FakeBus:
    def __init__(self, n):
        self.id = id(self)

    def write_byte_data(self, addr, reg, val):
        LOG.append((self.id, addr))

    def write_i2c_block_data(self, addr, reg, data):
        assert len(data) <= 32
        LOG.append((self.id, addr))

    def read_i2c_block_data(self, addr, reg, n):
        LOG.append((self.id, addr))
        return list(struct.pack(">hhh", *ACCEL))


sys.modules["smbus"] = types.SimpleNamespace(SMBus=FakeBus)
import face  # noqa: E402
import plen  # noqa: E402

tmp = Path(tempfile.mkdtemp())
plen.Robot.find_pwm = staticmethod(lambda gpio: (tmp / str(gpio)).mkdir() or tmp / str(gpio))
plen.STEP_MS = 4
robot = plen.Robot()
robot.play(plen.motions()["26"])                        # Twist Dance
assert robot.face.mood == "happy"
by = {}
for bus, addr in LOG:
    by.setdefault(bus, set()).add(addr)
assert by[robot.bus.id] == {0x40, 0x68}, "el hilo del robot solo habla con el PCA9685 y el IMU"
assert by[robot.face.bus.id] == {0x3C}, "el hilo de la cara solo habla con la OLED"
ACCEL[:] = [0, 0, -16384]                               # acostado
face.react(robot.face, robot.tilt, "happy")
assert robot.face.mood == "dizzy"
ACCEL[:] = [0, -14000, 8500]                            # unos 31 grados
face.react(robot.face, robot.tilt, "happy")
assert robot.face.mood == "worried"
robot.relax()
assert robot.face.mood == "sleepy"
print("ok")
