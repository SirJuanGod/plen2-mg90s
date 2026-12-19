"""Genera head.stl y chin.stl para una OLED 0.96" I2C a partir de ../stl (pip install trimesh manifold3d numpy scipy).

Cambia las medidas de abajo si tu modulo es distinto y ejecuta: python build.py
Coordenadas: las de ../stl/head.stl (x = ancho, y = fondo con la cara en y=0, z = alto), en mm.
"""
from pathlib import Path

import numpy as np
import trimesh

HERE = Path(__file__).parent

# --- Modulo OLED: MIDALO CON CALIBRE, la PCB varia segun el vendedor ---
PCB_W, PCB_H, PCB_T = 27.3, 27.8, 1.2
GLASS_TOP = 4.27               # del borde superior de la PCB (lado de pines) al vidrio
# Panel 0.96" (hoja de datos SAS1-09046-A)
GLASS_W, GLASS_H, GLASS_T = 26.7, 19.26, 1.4
ACTIVE_W, ACTIVE_H, ACTIVE_TOP = 21.744, 10.864, 2.1

# --- Ajustes de impresion ---
GAP = 0.3                      # holgura por lado
WINDOW_MARGIN = 0.35           # margen de la ventana alrededor de la zona activa
LIP = 0.8                      # grosor del marco delante del vidrio

# --- Posicion: centro del borde inferior delantero de la PCB, e inclinacion hacia arriba ---
CX, PCB_Y, PCB_Z, TILT = 19.8, 7.8, 63.2, 13.0

M = np.eye(4)                  # local (x, u = arriba por la pantalla, n = hacia fuera) -> cabeza
t = np.radians(TILT)
M[:3, :3] = np.array([[1, 0, 0], [0, np.sin(t), -np.cos(t)], [0, np.cos(t), np.sin(t)]])
M[:3, 3] = CX, PCB_Y, PCB_Z

GLASS_U1 = PCB_H - GLASS_TOP
ACTIVE_U = GLASS_U1 - ACTIVE_TOP - ACTIVE_H / 2


def box(x, y, z):
    return trimesh.creation.box(bounds=np.array([x, y, z], float).T)


def local_box(x, u, n):
    return box(x, u, n).apply_transform(M)


def oled():
    """Modulo en su sitio, para comprobar el encaje."""
    pcb = local_box((-PCB_W / 2, PCB_W / 2), (0, PCB_H), (-PCB_T, 0))
    glass = local_box((-GLASS_W / 2, GLASS_W / 2), (GLASS_U1 - GLASS_H, GLASS_U1), (0, GLASS_T))
    return pcb, glass


def load(name):
    return trimesh.load(HERE.parent / "stl" / name)


def build_head():
    head = load("head.stl")
    face = trimesh.PointCloud(head.vertices[head.vertices[:, 2] > 67.4]).convex_hull
    # Los ojos se tapan recortando la envolvente convexa, que coincide con la cara original.
    skin = trimesh.boolean.intersection([face, box((2, 37.6), (-1, 5.8), (70.3, 83))])
    bezel = trimesh.boolean.intersection([
        face, box((1, 38.6), (-5, 30), (70.3, 99)),
        local_box((-30, 30), (-10, 40), (-PCB_T, 20)),
    ])
    n0 = GLASS_T + 0.2
    w, h = ACTIVE_W / 2 + WINDOW_MARGIN, ACTIVE_H / 2 + WINDOW_MARGIN
    flare = trimesh.convex.convex_hull([
        (sx * (w + d), ACTIVE_U + sy * (h + d), n)
        for d, n in ((0, n0 + LIP), (9, n0 + LIP + 9)) for sx in (-1, 1) for sy in (-1, 1)])
    flare.apply_transform(M)
    cut = [
        flare,
        local_box((-w, w), (ACTIVE_U - h, ACTIVE_U + h), (0, 4)),
        local_box((-GLASS_W / 2 - GAP, GLASS_W / 2 + GAP), (-5, GLASS_U1 + GAP), (-1, n0)),
        local_box((-PCB_W / 2 - GAP, PCB_W / 2 + GAP), (-5, PCB_H + GAP), (-9, 0.1)),
        local_box((-6, 6), (GLASS_U1, PCB_H + GAP), (-1, 1.5)),   # soldaduras de los pines
    ]
    return trimesh.boolean.difference([trimesh.boolean.union([head, skin, bezel]), *cut])


def chin_to_head():
    """chin.stl viene en otra orientacion; esta matriz la monta bajo la cabeza."""
    return np.array([[0, 0, 1, .3], [0, 1, 0, 22.3], [-1, 0, 0, 77.1], [0, 0, 0, 1.]])


def build_chin():
    chin = load("chin.stl")
    chin.apply_transform(chin_to_head())
    # La malla original tiene aristas que solo se tocan en los laterales: 0.05 mm menos las elimina.
    chin = trimesh.boolean.intersection([chin, box((1.85, 37.75), (-5, 50), (50, 90))], check_volume=False)
    half = PCB_W / 2 + GAP + 0.2
    chin = trimesh.boolean.difference([
        chin,
        box((0, 40), (-1, 14), (70, 90)),                                         # soporte de LEDs
        box((CX - half, CX + half), (PCB_Y - 1, 14), (PCB_Z - 0.3, 90)),          # hueco de la PCB
    ])
    # Dos cunas que aprietan los bordes de la PCB contra el marco al cerrar la cabeza.
    behind = local_box((-30, 30), (-10, 18), (-20, -PCB_T - 0.2))
    reach = PCB_W / 2 - 2.5
    wedges = [trimesh.boolean.intersection([behind, box(x, (5, 17), (62, 79.4))])
              for x in ((2, CX - reach), (CX + reach, 37.6))]
    # Une cada cuna con la pared lateral, por fuera del hueco de la PCB.
    fill = [box(x, (8.5, 12), (62, 70)) for x in ((2, CX - half), (CX + half, 37.6))]
    return trimesh.boolean.union([chin, *wedges, *fill])


if __name__ == "__main__":
    head, chin = build_head(), build_chin()
    for name, m in (("head", head), ("chin", chin)):
        assert m.is_volume and m.body_count == 1, f"{name}: malla no valida"
    for part in oled():
        for name, m in (("head", head), ("chin", chin)):
            hit = trimesh.boolean.intersection([m, part])
            assert hit.is_empty or hit.volume < 0.01, f"la OLED choca con {name}: {hit.volume:.2f} mm3"
    hit = trimesh.boolean.intersection([head, chin])
    print(f"solape head/chin: {0 if hit.is_empty else hit.volume:.2f} mm3")
    head.export(HERE / "head.stl")
    chin.apply_transform(np.linalg.inv(chin_to_head()))
    chin.export(HERE / "chin.stl")
