"""Adapta las piezas de ../stl a servos MG90S (pip install trimesh manifold3d numpy). La mochila esta en ../stl-mochila.

Cada pieza se "corta" por planos lisos y se separan las mitades: los agujeros, pivotes y grosores no cambian.
Luego se vacia el hueco exacto del servo. Al MG90S se le cortan las dos orejas de montaje. Medidas en mm.
"""
from pathlib import Path

import numpy as np
import trimesh

HERE = Path(__file__).parent

# --- MG90S: MIDALO CON CALIBRE, hay muchas copias con medidas distintas ---
LENGTH, WIDTH = 22.8, 12.2
CASE_H = 23.0                  # de la base a la tapa plana
BOSS_H = 28.5                  # de la base al resalte redondo del eje
SHAFT_END = 6.0                # del eje al extremo corto del cuerpo
SPLINE = 4.6                   # agujero del horn: menor que el eje (4.8) para que muerda. Pruebe horn_test.stl
GAP = 0.2                      # holgura por lado

# --- Cuanto crece cada hueco respecto al servo original ---
H = 4.5                        # alto: el eje del MG90S acaba a 32.5 y el horn lo abraza 2.2; el original apoya a 26
W = 0.7                        # ancho, a cada lado
R = 0.9                        # separacion extra entre soporte y cubo
HEEL = 16                      # talon mas largo: la Pi y la shield pesan hacia atras
A = 4.2                        # tobillo mas alto, para que el cubo no toque el pie al balancearse

# pieza: {eje: [(plano, separacion), ...]}
bracket = {0: [(-8, H / 2), (8, H / 2)], 1: [(-2.7, R)]}
STRETCH = {
    "servo_bracket_shoulder_left": bracket, "servo_bracket_shoulder_right": bracket,
    "servo_bracket_hip_left": bracket, "servo_bracket_hip_right": bracket,
    "servo_box": {0: [(9, H)], 1: [(2.4, W), (11.2, W), (14, W), (22.8, W)], 2: [(9, H)]},
    "servo_box_mirror": {0: [(19.2, H)], 1: [(2.4, W), (11.2, W), (14, W), (22.8, W)], 2: [(9, H)]},
    "knee_left": {0: [(23.6, W), (32.4, W)], 1: [(-16, H)]},
    "knee_right": {0: [(23.6, W), (32.4, W)], 1: [(-16, H)]},
    "shin": {2: [(-18, H)]},
    "arm": {0: [(2.2, .6), (45.7, .6)], 2: [(12, H)]},
    "elbow_back": {2: [(12, H / 2)]}, "elbow_front": {2: [(5, H / 2)]},
    "hand": {0: [(-5, H / 2), (5, H / 2)]},
    "ankle_left_front": {1: [(13, H / 2)], 2: [(5, A)]},
    "ankle_left_back": {1: [(-30, H / 2)], 2: [(-3.5, A)]},
    "ankle_right_front": {1: [(20, H / 2)], 2: [(5, A)]},
    "ankle_right_back": {1: [(-13, H / 2)], 2: [(-3.5, A)]},
    "foot_left": {1: [(0, H), (21.5, HEEL)]}, "foot_right": {1: [(0, H), (21.5, HEEL)]},
    "body": {0: [(60, H)], 1: [(22, W), (31.1, W)], 2: [(26, H), (50.7, H)]},
    "chest": {0: [(20.4, H), (45.1, H)], 2: [(17.8, H)]},
    "servo_spacer": {0: [(-1.2, H)], 2: [(-39.65, H), (-14.95, H)]},
}
# pieza: [(punto del eje en la base del servo, hacia donde sale el eje, hacia donde va el cuerpo), ...]
SERVOS = {
    "servo_box": [((24.5, 6.8, 19.7), "-x", "-z"), ((19.7, 18.4, 24.5), "-z", "-x")],
    "servo_box_mirror": [((3.7, 6.8, 19.7), "+x", "-z"), ((8.5, 18.4, 24.5), "-z", "+x")],
    "knee_left": [((28, -29.2, -.5), "+y", "+z")], "knee_right": [((28, -29.2, 40.5), "+y", "-z")],
    "arm": [((42.3, 8.8, 24), "-z", "-x"), ((5.6, 8.8, 24), "-z", "+x")],
    "body": [((27.2, 26.57, 31.5), "-z", "+x"), ((27.2, 26.57, 45.2), "+z", "+x"),
             ((49, 26.57, 17.55), "+x", "+z"), ((49, 26.57, 59.17), "+x", "-z")],
}

# --- Guias para los cables (cinta de 3 hilos, de 4 x 1.3 mm). Son abiertas: la cinta entra de canto, sin pasar el conector ---
CABLE_W, CABLE_T = 4.6, 1.3
# pieza ya ensanchada: [(punto en la superficie, hacia fuera, direccion del cable, capas, columnas), ...]
GUIDES = {
    "shin": [((9, 9.15, H), "+z", "+x", 2, 1), ((-9, 9.15, H), "+z", "+x", 2, 1)],
    "knee_left": [((8, -33.1, 0), "-y", "+x", 3, 1)], "knee_right": [((8, -33.1, 40), "-y", "+x", 3, 1)],
    "servo_box": [((30.3, 7, 8), "+x", "+y", 3, 2)], "servo_box_mirror": [((2.4, 7, 8), "-x", "+y", 3, 2)],
    "arm": [((x, y, 26), n, "+x", 1, 1) for x in (19, 37) for y, n in ((0, "-y"), (17.6, "+y"))],
}


def moved(part, points):
    """Donde quedan unos puntos de la pieza original despues de ensancharla."""
    out = np.array(points, float)
    for axis, planes in STRETCH.get(part, {}).items():
        x = np.asarray(points, float)[..., axis]
        out[..., axis] += sum(d * (x > p) for p, d in planes)
    return out


def direction(code):
    v = np.zeros(3)
    v["xyz".index(code[1])] = 1 if code[0] == "+" else -1
    return v


def servo_pose(part, index):
    """Matriz del servo: x = largo, y = ancho, z = eje; origen en el eje, en la base."""
    at, shaft, body = SERVOS[part][index]
    z, x = direction(shaft), direction(body)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, np.cross(z, x), z, moved(part, at)
    return T


def servo(gap=0.0):
    half = WIDTH / 2 + gap
    case = trimesh.creation.box(bounds=[[-SHAFT_END - gap, -half, 0], [LENGTH - SHAFT_END + gap, half, CASE_H + gap]])
    boss = [trimesh.creation.cylinder(r + gap, BOSS_H - 1, sections=64).apply_translation([x, 0, (BOSS_H + 1) / 2])
            for x, r in ((0, SHAFT_END), (5.6, 2.9))]          # resalte del eje y engranaje pequeno
    return trimesh.boolean.union([case, *boss])


def guide(at, out, along, layers, columns):
    """Puente abierto por arriba que sujeta las cintas contra la pieza."""
    z, x = direction(out), direction(along)
    half, top = CABLE_W * columns / 2, .6 + CABLE_T * layers + .3
    box = lambda y, h: trimesh.creation.box(bounds=[[-2.5, y[0], h[0]], [2.5, y[1], h[1]]])
    m = [box((-half - 1.4, half + 1.4), (-.8, .6))]
    for s in (-1, 1):
        m += [box(sorted((s * half, s * (half + 1.4))), (-.8, top + 1.2)), box(sorted((s * 1, s * (half + 1.4))), (top, top + 1.2))]
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, np.cross(z, x), z, at
    return trimesh.boolean.union(m).apply_transform(T)


def hole(axis_point, y0, y1, diameter):
    """Cilindro a lo largo de y."""
    m = trimesh.creation.cylinder(diameter / 2, y1 - y0, sections=64)
    m.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
    return m.apply_translation([axis_point[0], (y0 + y1) / 2, axis_point[1]])


def load(part):
    return trimesh.load(HERE.parent / "stl" / f"{part}.stl")


def horn(diameter=SPLINE):
    return trimesh.boolean.difference([load("servo_horn"), hole((5.4, 5.4), 1.3, 4, diameter), hole((5.4, 5.4), -1, 2, 2.3)])


def build(part):
    m = load(part)
    m.vertices = moved(part, m.vertices)
    if part in SERVOS:
        m = trimesh.boolean.difference(
            [m] + [servo(GAP).apply_transform(servo_pose(part, i)) for i in range(len(SERVOS[part]))])
    if part in GUIDES:
        m = trimesh.boolean.union([m] + [guide(*g) for g in GUIDES[part]])
    if part.startswith("servo_bracket"):
        x, top, z = moved(part, (0, 4, -23 if part.endswith("right") else 0))
        m = trimesh.boolean.difference([m, hole((x, z), top - 2, top + 1, SPLINE), hole((x, z), top - 3.5, top - 1, 2.3),
                                        hole((x, z), -1, 1, 4.2)])
        ring = [(x + r * np.cos(t), top - 1, z + r * np.sin(t)) for r in (1, 2.2) for t in np.arange(0, 6.2, .3)]
        assert not m.contains(ring).any(), f"{part}: el agujero del eje no esta centrado"
    return m


if __name__ == "__main__":
    for part in STRETCH:
        m = build(part)
        # chest y hand ya vienen abiertas de origen; los laminadores las reparan solos.
        assert m.is_watertight or part in ("chest", "hand"), part
        loose = [p.volume for p in m.split(only_watertight=False) if abs(p.volume) > 1]
        assert len(loose) == 1, f"{part}: se parte en {len(loose)} trozos"
        m.export(HERE / f"{part}.stl")
        print(f"{part:30}{m.extents.round(1)}")
    horn().export(HERE / "servo_horn.stl")
    sizes = np.arange(4.4, 4.85, .1)                           # de izquierda a derecha; la tira sobresale junto al 4.4
    strip = [horn(d).apply_translation([13 * i, 0, 0]) for i, d in enumerate(sizes)]
    strip.append(trimesh.creation.box(bounds=[[-8, 1.5, 0], [13 * len(sizes) - 4, 3.5, 1.2]]))
    trimesh.boolean.union(strip).export(HERE / "horn_test.stl")
