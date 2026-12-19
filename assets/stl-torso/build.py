"""Torso que encierra la shield Freenove FNK0050 y la Raspberry Pi 5 (pip install trimesh manifold3d numpy).

Cuatro piezas: bastidor (sujeta los 4 servos, cuello, brazos y piernas), placa que aprieta los servos, pecho y espalda.
La shield y la Pi van sujetas DENTRO de la espalda: al quitarla salen con ella, con las baterias a la vista.
Coordenadas del robot en mm: x = adelante, y = izquierda, z = arriba; z = 0 es la altura original del cuello.
"""
import importlib.util
from pathlib import Path

import numpy as np
import trimesh

HERE = Path(__file__).parent
spec = importlib.util.spec_from_file_location("mg90s_parts", HERE.parent / "stl-mg90s" / "build.py")
mg90s = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mg90s)
union, cut = trimesh.boolean.union, trimesh.boolean.difference

# --- Shield con la Pi encima: MIDALO CON CALIBRE, son estimaciones de las fotos del manual ---
# Distancias desde el centro de los 4 agujeros (58 x 49, los de la Pi).
PCB_USB, PCB_END, PCB_H = 33.2, 49.7, 78    # hacia el lado de los USB, hacia el de los botones, y alto
USB_TIP = 55.5                 # punta de los puertos USB
BATTERY = 21.5                 # fondo del portapilas desde la placa
PCB_T, GAP_PI, PI_T = 1.6, 14, 18           # placa, separadores, y Pi con sus puertos
BUTTON = 12, 13                # centro de S1 y S2 desde el extremo y desde el borde de la placa

# --- Torso ---
HALF, TOP, BOTTOM = 56, 24.3, -59.1         # medio ancho, y alturas
SHOULDER = np.array([0, HALF + 1.8, 3.0])   # plano donde apoya el soporte del hombro
HIP = np.array([0, 25.3, BOTTOM - 1.8])
REAR, FRONT = -9.5, 14.5       # caras del bastidor
WALL, RIM = 1.8, 6.0           # pared de pecho y espalda, y solape con el bastidor
SIDE = 3.0                     # la shield va un poco hacia la izquierda, para centrar el conjunto
MID = (TOP + BOTTOM) / 2
PCB_X = REAR - 2 - BATTERY   # cara de la placa que mira al torso
BACK = PCB_X - PCB_T - GAP_PI - 1.4 - PI_T + .9 - WALL
HORN_FACE = 30.25              # de la base del servo al plano del soporte (stl-mg90s)


def box(x, y, z):
    return trimesh.creation.box(bounds=np.sort(np.array([x, y, z], float), axis=1).T)


def rod(axis, at, r, a, b):
    """Cilindro a lo largo de un eje, de a hasta b; at son las otras dos coordenadas."""
    m = trimesh.creation.cylinder(r, abs(b - a), sections=48)
    m.apply_transform(trimesh.geometry.align_vectors([0, 0, 1], np.eye(3)[axis]))
    return m.apply_translation(np.insert(np.array(at, float), axis, (a + b) / 2))


def shape(inset, x_open, x_end, edge):
    """Caja redondeada: abierta en x_open y con el canto redondeado en x_end."""
    s, pts = np.sign(x_end - x_open), []
    layers = [(x_open, 0)] + [(x_end - s * edge * (1 - np.sin(t)), edge * (1 - np.cos(t))) for t in np.radians([0, 20, 40, 60, 80, 90])]
    for x, extra in layers:
        d, r = inset + extra, max(7 - inset - extra * .3, 1.5)
        for sy in (-1, 1):
            for sz in (-1, 1):
                for t in np.radians(np.arange(0, 91, 15)):
                    pts.append((x, sy * (HALF - d - r + r * np.cos(t)), MID + sz * ((TOP - BOTTOM) / 2 - d - r + r * np.sin(t))))
    return trimesh.convex.convex_hull(pts)


def servo_poses():
    """Servos del torso: x = largo, y = ancho, z = eje; origen en la base."""
    out = []
    for s in (1, -1):
        for at, shaft, body in ((SHOULDER, (0, s, 0), (0, 0, -1)), (HIP, (0, 0, -1), (0, -s, 0))):
            T = np.eye(4)
            T[:3, 0], T[:3, 2] = body, shaft
            T[:3, 1] = np.cross(shaft, body)
            T[:3, 3] = at * [1, s, 1] - HORN_FACE * np.array(shaft)
            out.append(T)
    return out


SCREWS = [(s * y, z) for s in (-1, 1) for y, z in ((38, TOP), (44, BOTTOM))]       # pecho y espalda, M2 por arriba y por abajo
POSTS = [(-19, 12), (19, 12), (-46, -48), (46, -48), (0, -32)]                     # placa de servos, M2


def rim_screws(x, r, depth=14):
    return [rod(2, (x, y), r, z + (3 if z > 0 else -3), z - np.sign(z) * depth) for y, z in SCREWS]


def envelopes():
    return [mg90s.servo(mg90s.GAP).apply_transform(T) for T in servo_poses()]


def build_frame():
    ring = cut([shape(0, REAR, FRONT, .01), shape(WALL + 2.4, REAR - 1, FRONT + 1, .01)])
    solid = [ring, trimesh.boolean.intersection([shape(WALL, REAR, FRONT, .01), box((REAR, REAR + 3), (-60, 60), (-90, 60))]),
             box((REAR, FRONT - RIM), (-22, 22), (TOP - 3.5, TOP))]                # techo donde engancha el cuello
    for T in servo_poses():
        cradle = box((-mg90s.SHAFT_END - 2.6, mg90s.LENGTH - mg90s.SHAFT_END + 2.6), (-6.3, -REAR - .1), (-2.4, mg90s.CASE_H - 3))
        flip = np.diag([1, 1 if T[0, 1] < 0 else -1, 1, 1])                        # el fondo del hueco siempre hacia atras
        solid.append(cradle.apply_transform(T @ flip))
    solid += [rod(0, p, 3.2, REAR, 6.3) for p in POSTS]
    solid += [box((REAR, FRONT), (y - 4, y + 4), (z, z - np.sign(z) * 9)) for y, z in SCREWS]
    hollow = envelopes()
    for T in servo_poses():                                                        # el servo entra por delante, con el eje ya fuera
        ahead = np.sort([0, 30 * T[0, 1]])
        hollow.append(box((-mg90s.SHAFT_END - .3, 8.8), ahead, (mg90s.CASE_H, mg90s.BOSS_H + 3)).apply_transform(T))
    hollow += [box((-mg90s.SHAFT_END - 6, -mg90s.SHAFT_END + .5), (-4, 4), (0, 9)).apply_transform(T) for T in servo_poses()]  # cable
    hollow += [cut([shape(-9, REAR - 1, REAR + RIM, .01), shape(WALL + .15, REAR - 2, REAR + RIM + 1, .01)]),      # rebaje de la espalda
               cut([shape(-9, FRONT - RIM, FRONT + 1, .01), shape(WALL + .15, FRONT - RIM - 1, FRONT + 2, .01)])]  # rebaje del pecho
    # cuello: la misma ranura que body.stl
    hollow.append(trimesh.convex.convex_hull(union([rod(2, (0, y), 3.6, TOP - 9, TOP + 1) for y in (-3.1, 3.1)])))
    hollow += [box((REAR - 1, REAR + 4), (-22, 22), (-27, 7)), box((REAR - 1, REAR + 4), (-15, 15), (6, 19)),      # cables hacia la shield
               box((REAR - 1, REAR + 4), (-5.5, 5.5), (-57, -36)),
               box((REAR - 1, REAR + 4), (-41, -35), (-52, -32)), box((REAR - 1, REAR + 4), (35, 41), (-52, -32)),
               box((-5, 6), (-6, 6), (BOTTOM - 1, BOTTOM + 9))]                                                    # cables de las piernas
    hollow += [box((-5, 6), (s * 45, s * 60), (-38, -26)) for s in (-1, 1)]                                        # cables de los brazos
    hollow += [rod(0, p, .85, REAR + 2, 8) for p in POSTS]
    hollow += rim_screws(REAR + RIM / 2, .85, 11) + rim_screws(FRONT - RIM / 2, .85, 11)
    return cut([union(solid), *hollow])


def build_clamp():
    plate = [box((6.4, 9), (-50.5, 50.5), (-28, 16)), box((6.4, 9), (-50.5, 50.5), (-54, -27))]
    hollow = [rod(0, p, 1.2, 0, 20) for p in POSTS] + [box((0, 20), (s * 4, s * 14), (-22, 6)) for s in (-1, 1)]
    hollow += [box((0, 20), (s * 34, s * 47), (-22, 10)) for s in (-1, 1)] + [box((0, 20), (s * 12, s * 34), (-50, -38)) for s in (-1, 1)]
    hollow += [box((0, 20), (y - 4.4, y + 4.4), (z, z - np.sign(z) * 9.4)) for y, z in SCREWS]
    return cut([union(plate), *hollow])


def build_chest():
    tip = FRONT + 12
    m = cut([shape(0, FRONT - RIM, tip, 11), shape(WALL, FRONT - RIM - 1, tip - WALL, 10)])
    return cut([m, *rim_screws(FRONT - RIM / 2, 1.2)])


def stack():
    """Bateria, shield y Pi en su sitio, como cajas."""
    usb, end = SIDE - PCB_USB, SIDE + PCB_END
    pi = PCB_X - PCB_T - GAP_PI
    return {"battery": box((PCB_X, PCB_X + BATTERY), (SIDE - 31.5, SIDE + 48.5), (MID - 21, MID + 21)),
            "shield": box((PCB_X - PCB_T, PCB_X), (usb, end), (MID - PCB_H / 2, MID + PCB_H / 2)),
            "pi": box((pi - 1.4 - PI_T + 1.4, pi), (SIDE - USB_TIP, SIDE + 32.5), (MID - 28, MID + 28))}


def build_back():
    inner = shape(WALL, REAR + RIM + 1, BACK + WALL, 4)
    tub = cut([shape(0, REAR + RIM, BACK, 5), inner])
    end, usb, behind = SIDE + PCB_END, SIDE - PCB_USB, PCB_X - PCB_T
    solid, hollow = [], []
    for s in (-1, 1):
        z = MID + s * 33.5
        # lado de los botones: ranura donde se mete el canto de la placa
        solid.append(cut([box((behind - 4, PCB_X + 3), (end - 3, HALF), (z - 4, z + 4)), box((behind - .2, PCB_X + .2), (0, end + .4), (z - 9, z + 9))]))
        # lado de los USB: apoyo hasta el fondo, con un tornillo M2 que aprieta una pestana sobre la placa
        solid.append(box((BACK, behind), (usb - 9, usb + 3.5), (z - 4, z + 4)))
        hollow.append(rod(0, (usb - 4.7, z), .85, behind + 1, behind - 12))
        # agujeros para los pulsadores S1 y S2
        hollow.append(rod(0, (end - BUTTON[0], MID + s * (PCB_H / 2 - BUTTON[1])), 6.5, BACK - 1, BACK + 6))
    m = union([tub, *[trimesh.boolean.intersection([q, shape(WALL / 2, REAR + RIM + 1, BACK + WALL / 2, 4)]) for q in solid]])
    pi = stack()["pi"].bounds
    hollow.append(box((pi[0][0] - .6, pi[1][0] + 6), (-HALF - 1, -HALF + 8), (MID - 28.5, MID + 28.5)))            # USB y red; holgura para meter la placa
    hollow += [box((BACK - 1, BACK + 6), (y, y + 3), (MID - 20, MID + 20)) for y in range(-22, 24, 6)]            # ventilacion
    hollow += [box((pi[0][0] + 2, pi[1][0]), (y, y + 3), (TOP - 4, TOP + 1)) for y in range(-22, 24, 6)]
    return cut([m, *hollow, *rim_screws(REAR + RIM / 2, 1.2), *envelopes()])


def build_tab():
    """Pestana escalonada que sujeta la placa a la espalda; se imprimen 2."""
    return cut([union([box((0, 2.5), (0, 12), (0, 8)), box((-PCB_T, 1), (0, 8), (0, 8))]), rod(0, (4, 4), 1.2, -4, 4)])


PARTS = {"torso_frame": build_frame, "torso_clamp": build_clamp, "chest": build_chest, "back": build_back, "shield_tab": build_tab}

if __name__ == "__main__":
    made = {name: make() for name, make in PARTS.items()}
    for name, m in made.items():
        assert m.is_volume, name
        loose = [p.volume for p in m.split() if p.volume > 1]
        assert len(loose) == 1, f"{name}: {len(loose)} trozos {np.round(loose)}"
        m.export(HERE / f"{name}.stl")
        print(f"{name:14}{m.extents.round(1)} {m.volume * 1.1e-3:5.0f} g")
    things = {**made, **stack(), **{f"servo{i}": mg90s.servo().apply_transform(T) for i, T in enumerate(servo_poses())}}
    things.pop("shield_tab")
    names = list(things)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            hit = trimesh.boolean.intersection([things[a], things[b]])
            if not hit.is_empty and hit.volume > 1:
                print(f"CHOQUE {a} x {b}: {hit.volume:.0f} mm3 en {hit.bounds.round(1).tolist()}")
