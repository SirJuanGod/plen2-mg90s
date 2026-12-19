"""Mochila cerrada para la shield Freenove FNK0050 y la Raspberry Pi 5, sobre el torso estrecho de PLEN2.

pip install trimesh manifold3d numpy shapely
La base se atornilla a los 4 agujeros traseros de body.stl. La mochila lleva dentro la shield y la Pi, con los USB hacia
arriba, y se quita con 4 tornillos M2: salen juntas, con las baterias y los conectores de los servos a la vista.
Coordenadas del robot en mm: x = adelante, y = izquierda, z = arriba; z = 0 es la cara de arriba del torso.
"""
import importlib.util
from pathlib import Path

import numpy as np
import shapely
import trimesh
from shapely.geometry import MultiPoint

HERE = Path(__file__).parent
spec = importlib.util.spec_from_file_location("mg90s_parts", HERE.parent / "stl-mg90s" / "build.py")
mg90s = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mg90s)
union, cut, common = trimesh.boolean.union, trimesh.boolean.difference, trimesh.boolean.intersection

# --- Shield con la Pi encima: MIDALO CON CALIBRE, son estimaciones de las fotos del manual ---
# Distancias desde el centro de los 4 agujeros (49 x 58, los de la Pi).
PCB_USB, PCB_END, PCB_W = 33.2, 49.7, 78    # hacia el lado de los USB (arriba), hacia el de los botones (abajo), y ancho
USB_TIP = 55.5                 # punta de los puertos USB
BATTERY = 21.5                 # fondo del portapilas desde la placa
PCB_T, GAP_PI, PI_T = 1.6, 14, 18           # placa, separadores, y Pi con sus puertos
BUTTON = 12, 13                # centro de S1 y S2 desde el extremo y desde el borde de la placa

# --- Mochila ---
TORSO_TOP = 18.23              # body.stl: arriba = -x, ancho = z, fondo = y
HALF, TOP = 41.6, 42          # medio ancho (los brazos empiezan en 42.8) y altura (mas baja, rozan los muslos)
HOLES = TOP - 2.5 - USB_TIP    # altura del centro de los agujeros de la shield
BOTTOM = HOLES - PCB_END - 2.4
MID = (TOP + BOTTOM) / 2
FACE = -22.2                   # cara delantera: detras de la cabeza, los hombros y la cadera
PLATE, WALL, RIM = 1.6, 1.6, 6.0
PCB_X = FACE - PLATE - .3 - BATTERY         # cara de la placa que mira al torso
BACK = PCB_X - PCB_T - GAP_PI - PI_T - 3 - WALL    # 3 mm para que las esquinas de la Pi libren el redondeo
MOUNT_X = 17.7 - 26.57 - mg90s.W            # cara de los tornillos traseros del torso
a, b = mg90s.moved("body", [(27.53, 0, 13.36), (63.53, 0, 63.36)])
BOLTS = [(sy * (b[2] - a[2]) / 2, TORSO_TOP - x) for sy in (-1, 1) for x in (a[0], b[0])]
COMB = [-15.4 - 4 * i for i in range(8)]    # altura de las ranuras del peine
SCREWS = [(s * 31, z) for s in (-1, 1) for z in (TOP, BOTTOM)]
# MPU6050 en su conector de la shield (fila de fuera): centro, y ejes del sensor vistos desde el robot. Segun la
# serigrafia, Y apunta a los botones; con los botones abajo: X = izquierda, Y = ABAJO, Z = atras. Quieto lee Y = -1 g.
IMU_POS = (PCB_X - PCB_T - 12, -19, HOLES + PCB_USB - 18)
IMU_AXES = ((0, 1, 0), (0, 0, -1), (-1, 0, 0))


def box(x, y, z):
    return trimesh.creation.box(bounds=np.sort(np.array([x, y, z], float), axis=1).T)


def rod(axis, at, r, start, end):
    """Cilindro a lo largo de un eje; at son las otras dos coordenadas."""
    m = trimesh.creation.cylinder(r, abs(end - start), sections=48)
    m.apply_transform(trimesh.geometry.align_vectors([0, 0, 1], np.eye(3)[axis]))
    return m.apply_translation(np.insert(np.array(at, float), axis, (start + end) / 2))


# perfil de la mochila: x, medio ancho, altura de arriba, altura de abajo, radio de las esquinas
PROFILE = [(FACE, HALF, TOP, BOTTOM, 8), (PCB_X - 8, HALF, TOP, BOTTOM, 8), (PCB_X - 20, HALF - 2.5, TOP, BOTTOM + 4, 12),
           (BACK + 12, HALF - 6, TOP, BOTTOM + 10, 16), (BACK + 4, 34, TOP - .5, BOTTOM + 17, 13), (BACK, 31, TOP - 3, BOTTOM + 21, 12)]


def shape(inset, x0=FACE, x1=BACK - 20):
    """Cuerpo redondeado de la mochila, encogido (o crecido, si inset < 0), entre x0 y x1."""
    pts = []
    for x, half, top, bottom, r in PROFILE:
        x, r = x + (inset if x == BACK else 0), max(r - inset, 1.5)
        for sy in (-1, 1):
            for zc, sz in ((top - inset - r, 1), (bottom + inset + r, -1)):
                pts += [(x, sy * (half - inset - r + r * np.cos(t)), zc + sz * r * np.sin(t)) for t in np.radians(np.arange(0, 91, 10))]
    body = trimesh.convex.convex_hull(pts)
    return common([body, box((x0, x1), (-99, 99), (-199, 99))])


def stack():
    """Bateria, shield y Pi en su sitio, como cajas."""
    pi = PCB_X - PCB_T - GAP_PI
    corner = trimesh.creation.extrude_polygon(MultiPoint([(0, 0), (PCB_USB + PCB_END - 8, PCB_W - 8)]).envelope.buffer(4), PCB_T)
    corner.apply_transform([[0, 0, 1, PCB_X - PCB_T], [0, 1, 0, 4 - PCB_W / 2], [-1, 0, 0, HOLES + PCB_USB - 4], [0, 0, 0, 1]])
    return {"battery": box((PCB_X, PCB_X + BATTERY), (-21, 21), (HOLES - 48.5, HOLES + 31.5)), "shield": corner,
            "pi": box((pi - PI_T, pi), (-28, 28), (HOLES - 32.5, HOLES + USB_TIP))}


def build_base():
    """Placa delantera de la mochila, con el marco que la une al torso y 4 patas para los tornillos."""
    solid = [cut([shape(0, FACE, FACE - PLATE), shape(-9, FACE - .6, FACE - 9)])]                        # canto visible
    solid.append(shape(WALL + .15, FACE, FACE - PLATE))
    solid.append(cut([shape(WALL + .15, FACE, FACE - PLATE - RIM), shape(WALL + 2, FACE + 1, FACE - 20)]))  # marco donde encaja la mochila
    window = box((0, -60), (-24.5, 24.5), (-56.5, -2.5))
    skirt = cut([box((MOUNT_X - 3.2, FACE - .5), (-34, 34), (-58.5, -.5)), box((0, -60), (-32.4, 32.4), (-57, -2))])
    solid += [skirt] + [rod(0, p, 4, MOUNT_X, FACE - .5) for p in BOLTS]
    solid += [box((MOUNT_X - 3.2, FACE - .5), (np.sign(y) * 29, np.sign(y) * 33), (z - 2, z + 2)) for y, z in BOLTS]
    solid += [box((FACE - .5, FACE - PLATE - RIM), (y - 4, y + 4), (z - np.sign(z) * 2, z - np.sign(z) * 8)) for y, z in SCREWS]
    # Cables. Abajo entran los de las piernas, por los hombros los de los brazos, y el peine reparte uno por ranura
    # (la muesca redonda marca la ranura de arriba: puerto 7 a la derecha del robot y 8 a la izquierda).
    combs = []
    for s in (-1, 1):
        combs += [box((MOUNT_X - 4.2, FACE + 1.5), (s * 3, s * 17), (-60, -56)), box((FACE + 1, FACE - 9), (s * 31, s * 37.5), (2.5, 12.5))]
        combs += [box((FACE + 1, FACE - PLATE - 1), (s * 24, s * 30), (z - .9, z + .9)) for z in COMB]
        combs.append(rod(0, (s * 24.5, COMB[0]), 1.6, FACE + 1, FACE - PLATE - 1))
    hollow = [window, *combs] + [rod(0, p, 1.2, 0, -60) for p in BOLTS] + [rod(0, p, 2.3, MOUNT_X - 2.4, -60) for p in BOLTS]
    hollow += [rod(2, (FACE - PLATE - RIM / 2, y), .85, z + 1, z - np.sign(z) * 10) for y, z in SCREWS]
    return cut([union(solid), *hollow])


def build_pack():
    start = FACE - .6
    tub = cut([shape(0, start, BACK), shape(WALL, FACE + 1, BACK + WALL)])
    behind, end, usb = PCB_X - PCB_T, HOLES - PCB_END, HOLES + PCB_USB
    solid, hollow = [], []
    for s in (-1, 1):
        y = s * 31
        # abajo: ranura donde se mete el canto de la placa
        solid.append(cut([box((behind - 4, PCB_X + 3), (y - 4, y + 4), (end + 3, BOTTOM)),
                          box((behind - .2, PCB_X + .2), (y - 9, y + 9), (end - .4, 0))]))
        # arriba: apoyo con un tornillo M2 que aprieta una pestana sobre la placa
        solid.append(box((behind - 16, behind), (s * 30.5, s * 99), (usb - 3.5, usb + 9)))
        solid.append(box((BACK, behind), (s * 30.5, s * 36), (usb - 3.5, usb + 9)))
        hollow.append(rod(0, (s * 33.5, usb + 4.7), .85, behind + 1, behind - 12))
        hollow.append(rod(0, (s * (PCB_W / 2 - BUTTON[1]), end + BUTTON[0]), 5.5, BACK - 9, behind - 14))  # S1 y S2
        hollow += [box((x, x + 2.6), (s * 25, s * 60), (-30, 8)) for x in np.arange(BACK + 13, behind - 4, 6)]  # ventilacion lateral
    pocket = common([shape(-2.2), box((BACK - 9, BACK + 9), (-17, 17), (BOTTOM + 24, BOTTOM + 45))])
    m = union([tub, cut([pocket, shape(WALL / 2)]), *[common([q, shape(WALL / 2)]) for q in solid]])
    pi = stack()["pi"].bounds
    hollow.append(box((pi[0][0] - .5, pi[1][0] + 6), (-28.6, 28.6), (TOP - 9, TOP + 9)))                  # USB y red, bajo la solapa
    hollow += [box((BACK - 9, BACK + 5), (y, y + 2.6), (-22, -8)) for y in np.arange(-19.3, 18, 6)]        # ventilacion trasera
    hollow.append(rod(0, (0, 2), .85, BACK - 5, BACK + 9))
    hollow += [rod(2, (FACE - PLATE - RIM / 2, y), 1.2, z + 3, z - np.sign(z) * 5) for y, z in SCREWS]
    return cut([m, *hollow])


def build_flap():
    """Solapa que tapa los USB; un tornillo M2 hace de broche."""
    cover = cut([shape(-1.8), shape(-.2)])
    keep = box((PCB_X - 6, BACK - 9), (-31.5, 31.5), (-3, TOP + 9))
    clasp = common([shape(-3.4), box((BACK - 9, BACK + 9), (-6, 6), (-3, 7))])
    return cut([union([common([cover, keep]), cut([clasp, shape(-.2)])]), rod(0, (0, 2), 1.2, BACK - 9, BACK + 9)])


def build_strap():
    """Tirante: abraza el pecho y pasa por encima del hombro hasta la mochila. Se imprimen 2, de canto."""
    chest = mg90s.build("chest").vertices
    place = np.c_[26.15 - chest[:, 1] + 8.8 + mg90s.W, chest[:, 0] - mg90s.moved("chest", (32.74, 0, 32.23))[0],
                  chest[:, 2] - mg90s.moved("chest", (32.74, 0, 32.23))[2] - 27.3]
    band = place[(abs(place[:, 1]) > 8) & (abs(place[:, 1]) < 34)]
    torso = MultiPoint([*band[:, [0, 2]], (-12.5, 0), (-12.5, -59), (9, 0)]).convex_hull
    front = torso.buffer(1.9).difference(torso.buffer(.2)).intersection(shapely.box(-9, -47, 60, 9))
    over = shapely.box(FACE + .2, .2, -8, 1.9)
    outline = front.union(over).buffer(.02).simplify(.01)
    assert outline.geom_type == "Polygon", "el tirante sale partido"
    m = trimesh.creation.extrude_polygon(outline, 9)
    return m.apply_transform([[1, 0, 0, 0], [0, 0, -1, 29], [0, 1, 0, 0], [0, 0, 0, 1]])


def build_tab():
    """Pestana escalonada que sujeta la placa a la mochila; se imprimen 2."""
    return cut([union([box((0, 2.5), (0, 8), (0, 12)), box((-PCB_T, 1), (0, 8), (4, 12))]), rod(0, (4, 8), 1.2, -4, 4)])


PARTS = {"pack_base": build_base, "pack": build_pack, "pack_flap": build_flap, "strap": build_strap, "shield_tab": build_tab}

if __name__ == "__main__":
    made = {name: make() for name, make in PARTS.items()}
    for name, m in made.items():
        assert m.is_volume, name
        loose = [p.volume for p in m.split() if p.volume > 1]
        assert len(loose) == 1, f"{name}: {len(loose)} trozos {np.round(loose)}"
        m.export(HERE / f"{name}.stl")
        print(f"{name:12}{m.extents.round(1)} {m.volume * 1.1e-3:5.0f} g")
    things = {**made, **stack()}
    things.pop("shield_tab")
    names = list(things)
    for i, p in enumerate(names):
        for q in names[i + 1:]:
            hit = common([things[p], things[q]])
            if not hit.is_empty and hit.volume > 1:
                print(f"CHOQUE {p} x {q}: {hit.volume:.0f} mm3 en {hit.bounds.round(1).tolist()}")
