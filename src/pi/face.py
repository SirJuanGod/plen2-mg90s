"""
    python face.py demo       expresiones en la pantalla
    python face.py preview    guarda assets/img/face_preview.png
"""
import random
import struct
import sys
import threading
import time
import zlib
from pathlib import Path

import numpy as np

W, H = 128, 64
ADDRESS = 0x3C
FPS = 12
ROTATE = False

MOODS = {
    "neutral": {},
    "happy": dict(smile=True),
    "focused": dict(open=0.55),
    "determined": dict(open=0.75, brow=0.45),
    "worried": dict(open=0.9, brow=-0.45),
    "surprised": dict(kind="round"),
    "sleepy": dict(open=0.08),
    "dizzy": dict(kind="x"),
}

BY_NAME = [("Get_Up", "dizzy"), ("Sneeze", "surprised"), ("Relax", "sleepy"), ("Breathing", "sleepy"),
           ("Stretch", "sleepy"), ("Dance", "happy"), ("Wiggle", "happy"), ("Twist", "happy"), ("Hug", "happy"),
           ("Clap", "happy"), ("High-five", "happy"), ("Bow", "happy"), ("Propose", "happy"), ("Kick", "determined"),
           ("Dribble", "determined"), ("Defense", "determined"), ("Balance", "determined"), ("Ina_Bauer", "determined"),
           ("Upright", "determined"), ("Throw", "determined"), ("Brake", "worried")]

Y, X = np.mgrid[0:H, 0:W]


def mood_for(name):
    return next((mood for word, mood in BY_NAME if word in name), "focused")


def eye(cx, cy, inner, open=1.0, brow=0.0, smile=False, kind="rect"):
    if kind == "x":
        box = (np.abs(X - cx) <= 11) & (np.abs(Y - cy) <= 11)
        return box & ((np.abs((X - cx) - (Y - cy)) <= 3) | (np.abs((X - cx) + (Y - cy)) <= 3))
    if kind == "round":
        return (X - cx) ** 2 + (Y - cy) ** 2 <= 16 ** 2
    w, h = 13, max(1.5, 17 * open)
    r = min(7, h)
    dx, dy = np.clip(np.abs(X - cx) - (w - r), 0, None), np.clip(np.abs(Y - cy) - (h - r), 0, None)
    mask = dx ** 2 + dy ** 2 <= r ** 2
    if brow:
        side = np.sign(brow) * inner * (X - cx) / w
        mask &= Y >= cy - h + abs(brow) * h * (1 + side)
    if smile:
        outer = (X - cx) ** 2 / w ** 2 + (Y - cy - 6) ** 2 / 14 ** 2 <= 1
        inner = (X - cx) ** 2 / (w - 6) ** 2 + (Y - cy - 6) ** 2 / 8 ** 2 <= 1
        return outer & ~inner & (Y <= cy + 6)
    return mask


def draw(mood="neutral", gaze=(0.0, 0.0), blink=False):
    p = dict(MOODS[mood])
    if blink and p.get("kind", "rect") == "rect":
        p["open"] = min(p.get("open", 1.0), 0.08)
    gx, gy = 9 * np.clip(gaze[0], -1, 1), 7 * np.clip(gaze[1], -1, 1)
    return eye(36 + gx, 32 + gy, +1, **p) | eye(92 + gx, 32 + gy, -1, **p)


def pages(frame):
    return np.packbits(frame.reshape(8, 8, W), axis=1, bitorder="little").reshape(8, W)


class Face:

    def __init__(self, bus=None):
        if bus is None:
            import smbus
            bus = smbus.SMBus(1)
        self.bus, self.mood, self.target, self.gaze, self.sent = bus, "neutral", np.zeros(2), np.zeros(2), None
        remap = [0xA0, 0xC0] if ROTATE else [0xA1, 0xC8]
        self.command([0xAE, 0xD5, 0x80, 0xA8, 0x3F, 0xD3, 0x00, 0x40, 0x8D, 0x14, 0x20, 0x00, *remap,
                      0xDA, 0x12, 0x81, 0xCF, 0xD9, 0xF1, 0xDB, 0x40, 0xA4, 0xA6, 0xAF])
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def command(self, codes):
        for c in codes:
            self.bus.write_byte_data(ADDRESS, 0x00, c)

    def look(self, x, y=0.0):
        self.target[:] = x, y

    def close(self):
        self.running = False
        self.thread.join()
        try:
            self.show(draw(self.mood, self.target))
        except OSError:
            pass

    def show(self, frame):
        new = pages(frame)
        for page in range(8):
            if self.sent is not None and np.array_equal(new[page], self.sent[page]):
                continue
            self.command([0x21, 0, W - 1, 0x22, page, page])
            for i in range(0, W, 32):
                self.bus.write_i2c_block_data(ADDRESS, 0x40, new[page, i:i + 32].tolist())
        self.sent = new

    def _loop(self):
        blink_at = time.monotonic() + random.uniform(2, 5)
        while self.running:
            now = time.monotonic()
            self.gaze += 0.35 * (self.target - self.gaze)
            blink = now > blink_at
            if now > blink_at + 0.12:
                blink_at = now + random.uniform(2, 6)
            try:
                self.show(draw(self.mood, self.gaze, blink))
            except OSError:            # un fallo del bus no debe tumbar al robot: se reintenta en el siguiente cuadro
                self.sent = None
            time.sleep(1 / FPS)


def gaze_from(angles, joints):
    a = dict(zip(joints, angles))
    side = (a["left_thigh_roll"] + a["right_thigh_roll"]) / 2
    forward = (a["left_thigh_pitch"] - a["right_thigh_pitch"]) / 2
    return side / 12, forward / 20


class Tilt:

    def __init__(self, bus):
        self.bus = bus
        bus.write_byte_data(0x68, 0x6B, 0)

    def degrees(self):
        raw = self.bus.read_i2c_block_data(0x68, 0x3B, 6)
        ax, ay, az = struct.unpack(">hhh", bytes(raw))
        g = max(1.0, (ax * ax + ay * ay + az * az) ** 0.5)
        return float(np.degrees(np.arccos(np.clip(-ay / g, -1, 1))))


def react(face, tilt, mood):
    if tilt is None:
        face.mood = mood
        return
    try:
        angle = tilt.degrees()
    except OSError:
        angle = 0.0
    face.mood = "dizzy" if angle > 50 else "worried" if angle > 25 else mood


def png(frame, path, scale=3):
    img = np.kron(frame.astype(np.uint8) * 255, np.ones((scale, scale), np.uint8))
    raw = b"".join(b"\x00" + row.tobytes() for row in img)
    chunk = lambda kind, data: struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    Path(path).write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", *img.shape[::-1], 8, 0, 0, 0, 0))
                           + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def check():
    frame = np.zeros((H, W), bool)
    frame[9, 5] = True
    assert pages(frame)[1, 5] == 0b10 and pages(frame).sum() == 2
    for mood in MOODS:
        for gaze in ((0, 0), (1, 1), (-1, -1)):
            f = draw(mood, gaze)
            assert 40 < f.sum() < W * H // 3, (mood, gaze, f.sum())
            assert not f[:, :2].any() and not f[:, -2:].any(), mood
    assert mood_for("26_Twist_Dance") == "happy" and mood_for("46_Walk_Forward") == "focused"
    joints = ["left_thigh_roll", "right_thigh_roll", "left_thigh_pitch", "right_thigh_pitch"]
    assert gaze_from([10, 10, 0, 0], joints)[0] > 0 and gaze_from([0, 0, 10, -10], joints)[1] > 0


if __name__ == "__main__":
    check()
    if sys.argv[1:] == ["preview"]:
        rows = [np.hstack([np.pad(draw(m, g), 1, constant_values=True) for m in MOODS]) for g in ((0, 0), (0.8, 0.5))]
        png(np.vstack(rows), Path(__file__).resolve().parents[2] / "assets" / "img" / "face_preview.png")
        print("guardado face_preview.png:", ", ".join(MOODS), "(arriba mirando al frente, abajo mirando a un lado)")
    elif sys.argv[1:] == ["demo"]:
        face = Face()
        for mood in MOODS:
            print(mood)
            face.mood = mood
            for x in (0, 1, -1, 0):
                face.look(x, 0.3 * x)
                time.sleep(0.6)
        face.mood = "neutral"
        time.sleep(1)
        face.close()
    else:
        print(__doc__)
