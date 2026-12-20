"""Optimiza todas las piezas STL del robot y guarda las nuevas en assets/stl-new/, sin tocar las originales.

    python diseno/cargas_mujoco.py --robots 4 --salida diseno/resultados/cargas.npz
    python diseno/optimizar_todo.py --cargas diseno/resultados/cargas.npz --procesos 3

Para cada pieza (cada STL que usa plen2.xml) arma un caso de topologia.py automaticamente:
  - dominio: la propia STL, asi la pieza nueva encaja donde iba la vieja;
  - macizo: el material cerca de los ejes de las articulaciones que la cruzan (cilindros), el que toca a otras
    piezas o servos del mismo cuerpo o de los vecinos (superficies de montaje) y el que rodea cualquier agujero o
    alojamiento (tornillos, cuernos y cajas de servo); los agujeros libres llevan la fuerza del apoyo repartida;
  - apoyo: el eje de la articulacion del propio cuerpo; si no lo cruza, el de un hijo (en el torso, el lado de las
    piernas); si no cruza ninguno, las superficies de contacto;
  - cargas: las de MuJoCo en los otros ejes, en la planta del pie si toca el suelo, o, si no hay otra, el peso
    propio con 3 g en cada eje. Un caso por componente (Fx, Fy, Fz, Tx, Ty, Tz) con su percentil 99.9.
Prueba fraccion de volumen 0.5 y 0.7; acepta la primera que cumple el factor de seguridad en todos los usos de la
pieza y no deja piezas sueltas. La STL nueva es la interseccion exacta con la original, asi ningun agujero queda
tapado por el voxel. Si ninguna cumple, copia la original. Las piezas espejo se obtienen reflejando.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import types
import xml.etree.ElementTree as ET
from multiprocessing import Pool
from pathlib import Path

import mujoco
import numpy as np
import trimesh
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).parent))
import topologia as tp                                         # noqa: E402

ROOT = Path(__file__).parent.parent
XML = ROOT / "src" / "sim" / "plen2.xml"
ASSETS = ROOT / "assets"
NEW = ASSETS / "stl-new"
OUT = Path(__file__).parent / "resultados" / "piezas"
MANUAL = {}                           # casos hechos a mano que reemplazan al automatico: {stl: carpeta}

VOXELS_MM = (0.5, 0.75, 1.0)          # el mayor que reproduce el volumen de la pieza con error < VOXEL_TOL
VOXEL_TOL = 0.05
MAX_ELEMENTS = 60000                  # elementos dentro de la pieza: tiempo de calculo
MAX_GRID = 700000                     # elementos de la caja: memoria
AXIS_RADIUS_MM = 4.0                  # material del eje: a menos de este radio de la linea del eje
AXIS_HALF_MM = 25.0                   # y a menos de esto del punto de la articulacion a lo largo del eje
AXIS_MIN_ELEMENTS = 8                 # menos elementos: el eje no cruza la pieza
JOINT_NEAR_M = 0.020                  # un vecino cuyo centro esta a menos de esto de un eje transmite su carga
CONTACT_MM = 0.75                     # distancia a otra pieza que cuenta como superficie de montaje
FLOOR_M = 0.001                       # piezas a menos de esto del punto mas bajo del robot tocan el suelo
HOLE_RING_MM = 2.0                    # material a menos de esto de un agujero o alojamiento (tornillos, cuernos, servos)
HOLE_FINE_MM = 0.25                   # voxel para encontrar los agujeros: los de tornillo miden ~2 mm
SOLE_MM = 1.0                         # espesor de la planta del pie
INERTIA_G = 3.0                       # peso propio con 3 g cuando la pieza no lleva otra carga
G = 9.81
FRACTIONS = (0.5, 0.7)
PERCENTILE = 99.9
MATERIAL = {"_fuente": "PLA impreso, valores conservadores por la anisotropia entre capas", "E_MPa": 2300, "nu": 0.35,
            "resistencia_MPa": 30, "densidad_g_cm3": 1.24}
SAFETY = {"_fuente": "uso educativo: paredes de al menos 2 mm y margen x3 frente a golpes",
          "espesor_minimo_mm": 2.0, "factor_seguridad_minimo": 3.0, "margen_apoyo_mm": 1.0}


def quat_mat(q):
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, np.asarray(q, float))
    return m.reshape(3, 3)


def instances():
    """Cada uso de una STL: cuerpo, pose de la geometria en el cuerpo (m) y archivo."""
    root = ET.parse(XML).getroot()
    files = {m.get("name"): m.get("file") for m in root.iter("mesh")}
    signs = {}                                                 # escala negativa = espejo de la misma STL
    for m in root.iter("mesh"):
        scale = np.array(m.get("scale").split(), float)
        assert np.allclose(np.abs(scale), 0.001), f"{m.get('name')}: escala distinta de mm"
        signs[m.get("name")] = np.diag(np.sign(scale))
    out = []
    for body in root.iter("body"):
        for g in body.findall("geom"):
            if g.get("type") != "mesh":
                continue
            assert not any(g.get(k) for k in ("euler", "axisangle", "xyaxes", "zaxis", "fromto")), g.get("name")
            pos = np.array(g.get("pos", "0 0 0").split(), float)
            R = quat_mat(np.array(g.get("quat", "1 0 0 0").split(), float)) @ signs[g.get("mesh")]   # ortogonal: R^-1 = R^T
            out.append(dict(body=body.get("name"), geom=g.get("name"), file=files[g.get("mesh")], pos=pos, R=R))
    return out


def body_to_body(m, a, b):
    """Transformacion (R, p) que lleva coordenadas del cuerpo b a las del cuerpo a, con las articulaciones en 0."""
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    Ra, Rb = d.xmat[a].reshape(3, 3), d.xmat[b].reshape(3, 3)
    return Ra.T @ Rb, Ra.T @ (d.xpos[b] - d.xpos[a])


INSIDE = {}


def inside_cached(path, h, origin, size):
    key = (str(path), h, tuple(np.round(origin, 6)), tuple(size))
    if key not in INSIDE:
        INSIDE[key] = tp.inside_grid(trimesh.load(path).apply_translation(origin), tp.Grid(size, h))
    return INSIDE[key]


def grid_for(path):
    """El voxel mas grueso que reproduce el volumen de la pieza; si ninguno, el mas fino que cabe en memoria."""
    part = trimesh.load(path)
    lo, hi = part.bounds
    ref = abs(part.volume)                                     # con pocos bordes abiertos el volumen con signo sirve
    fits = []
    for h in sorted(VOXELS_MM, reverse=True):                  # de grueso a fino: los finos son caros
        if not part.is_watertight and h < 0.75:                # numero de giro: 0.5 mm tardaria ~20 min por pasada
            continue
        origin = -lo + 2 * h
        size = np.ceil((hi - lo + 4 * h) / h) * h
        if np.prod(np.round(size / h)) > MAX_GRID:
            continue
        inside = inside_cached(path, h, origin, size)
        if inside.sum() > MAX_ELEMENTS:
            continue
        err = abs(inside.sum() * h ** 3 / ref - 1)
        fits.append((h, origin, size, err))
        if err < VOXEL_TOL:
            return fits[-1]
    assert fits, f"{path}: ninguna malla cabe en memoria"
    return fits[-1]


def hole_rings(path, h, origin, size, inside):
    """Voxeles de la malla del caso a menos de HOLE_RING_MM de un agujero de la STL.

    Agujero: vacio rodeado de material en algun corte plano x, y o z (tornillos, ejes, cuernos de servo,
    alojamientos de servos). Se buscan con voxel fino si la STL es cerrada; si no, con el del caso."""
    from scipy import ndimage
    part = trimesh.load(path)
    nel = np.round(np.asarray(size) / h).astype(int)
    hf = HOLE_FINE_MM if part.is_watertight else h
    r = int(round(h / hf))
    assert abs(r * hf - h) < 1e-9, (h, hf)
    fine = types.SimpleNamespace(h=hf, nel=nel * r)
    solid = (tp.inside_grid(part.apply_translation(origin), fine) if r > 1 else inside).reshape(nel * r, order="F")
    plane = [np.zeros((3, 3, 3), bool) for _ in range(3)]
    holes = np.zeros_like(solid)
    for ax, st in enumerate(plane):                            # conectividad solo dentro del corte normal a ax
        idx = [slice(None)] * 3
        idx[ax] = 1
        st[tuple(idx)] = ndimage.generate_binary_structure(2, 1)
        holes |= ndimage.binary_fill_holes(solid, st) & ~solid
    if not holes.any():
        return np.zeros(len(inside), bool)
    ring = solid & (ndimage.distance_transform_edt(~holes) * hf <= HOLE_RING_MM)
    ring = ring.reshape(nel[0], r, nel[1], r, nel[2], r).any((1, 3, 5))   # voxel del caso con algo de anillo
    return ring.ravel(order="F") & inside


def keep_mesh(cfg, h, origin, size):
    """Superficie de las zonas macizas, un voxel mas gruesa, en mm de la STL: al cortarla con la original da su forma exacta."""
    from scipy import ndimage
    from skimage import measure
    nel = np.round(np.asarray(size) / h).astype(int)
    keep = np.load(ROOT / cfg["mascaras_npz"])["macizo"].reshape(nel, order="F")
    keep = np.pad(ndimage.binary_dilation(keep), 1)
    v, f, _, _ = measure.marching_cubes(keep.astype(float), 0.5, spacing=(h,) * 3)
    mesh = trimesh.Trimesh(v - 0.5 * h - origin, f)            # indice con relleno i -> centro (i - 1 + 0.5) h
    mesh.fix_normals()
    assert mesh.is_watertight and mesh.volume > 0
    return mesh


def build_case(inst, m, loads, h, origin, size, name, folder):
    """Caso de topologia.py para un uso de la pieza. Coordenadas de malla = STL (mm) + origin."""
    g = tp.Grid(size, h)
    path = ASSETS / inst["file"]
    inside = inside_cached(path, h, origin, size)
    pts = g.centers - origin                                    # centros en mm del STL
    to_stl = lambda p_body: (inst["R"].T @ (np.asarray(p_body) - inst["pos"]).T).T * 1000   # cuerpo (m) -> STL (mm)
    rot = lambda v_body: (inst["R"].T @ np.asarray(v_body).T).T
    b = m.body(inst["body"]).id
    names = list(loads["cuerpos"])

    def axis_mask(point_b, axis_b):
        p, a = to_stl(point_b), rot(axis_b)
        a = a / np.linalg.norm(a)
        rel = pts - p
        along = rel @ a
        return inside & (np.linalg.norm(rel - np.outer(along, a), axis=1) < AXIS_RADIUS_MM) & (np.abs(along) < AXIS_HALF_MM)

    def series(key, body_name, frame):
        i = names.index(body_name)
        return rot(loads[f"{key}_{frame}"][:, i])

    interfaces = []                                             # (nombre, mascara, fuerza(t), par(t), es_padre, lleva_al_pie)
    if m.body_jntnum[b] and m.jnt_type[m.body_jntadr[b]] != 0:
        j = m.body_jntadr[b]
        interfaces.append(["eje_" + inst["body"], axis_mask(m.jnt_pos[j], m.jnt_axis[j]),
                           series("fuerza", inst["body"], "propio"), series("par", inst["body"], "propio"), True, False,
                           m.jnt_pos[j]])
    for c in range(m.nbody):
        if m.body_parentid[c] != b or c == b or not m.body_jntnum[c]:
            continue
        j = m.body_jntadr[c]
        Rc, pc = body_to_body(m, b, c)
        leads_to_foot = any("foot" in m.body(k).name for k in range(m.nbody) if is_descendant(m, k, c))
        interfaces.append(["eje_" + m.body(c).name, axis_mask(pc + Rc @ m.jnt_pos[j], Rc @ m.jnt_axis[j]),
                           series("fuerza", m.body(c).name, "padre"), series("par", m.body(c).name, "padre"),
                           False, leads_to_foot, pc + Rc @ m.jnt_pos[j]])

    contact = np.zeros(len(pts), bool)                          # superficies de montaje con otras piezas y servos
    groups = {}                                                 # vecino -> (mascara de contacto, distancia al ancla en m)
    own_joint = m.body_jntnum[b] and m.jnt_type[m.body_jntadr[b]] != 0
    if own_joint:                                               # ancla: por donde entra la carga al cuerpo
        anchor = m.jnt_pos[m.body_jntadr[b]]
    else:                                                       # torso: la cadera mas cercana (lado del suelo)
        hips = [body_to_body(m, b, c)[1] for c in range(m.nbody) if m.body_parentid[c] == b and
                any("foot" in m.body(k).name for k in range(m.nbody) if is_descendant(m, k, c))]
        anchor = min(hips, key=lambda q: np.linalg.norm(to_stl(q) - pts[inside].mean(0))) if hips else np.zeros(3)
    near_bodies = {b, m.body_parentid[b], *[c for c in range(m.nbody) if m.body_parentid[c] == b]} - {0}
    for nb in near_bodies:
        Rn, pn = body_to_body(m, b, nb)
        for gid in range(m.ngeom):
            if m.geom_bodyid[gid] != nb or m.geom(gid).name == inst["geom"] or m.geom_rgba[gid, 3] == 0:
                continue
            gname = m.geom(gid).name
            if m.geom_type[gid] == mujoco.mjtGeom.mjGEOM_BOX:
                Rg, pg = Rn @ quat_mat(m.geom_quat[gid]), Rn @ m.geom_pos[gid] + pn
                local = (Rg.T @ (inst["R"] @ (pts.T / 1000) + inst["pos"][:, None] - pg[:, None])).T * 1000
                gap = np.linalg.norm(np.maximum(np.abs(local) - m.geom_size[gid] * 1000, 0), axis=1)
                hit = inside & (gap < CONTACT_MM)
                contact |= hit
                groups[gname] = (hit, pg)
            elif m.geom_type[gid] == mujoco.mjtGeom.mjGEOM_MESH:
                other = next(o for o in ALL if o["geom"] == gname)
                mesh = trimesh.load(ASSETS / other["file"])
                Rg, pg = Rn @ other["R"], Rn @ other["pos"] + pn          # STL vecino (mm) -> cuerpo b (m)
                corners = to_stl((Rg @ (trimesh.bounds.corners(mesh.bounds).T / 1000)).T + pg)
                lo_s, hi_s = pts[inside].min(0) - CONTACT_MM - h, pts[inside].max(0) + CONTACT_MM + h
                if np.any(corners.max(0) < lo_s) or np.any(corners.min(0) > hi_s):
                    continue                                    # cajas separadas: no se tocan
                surf = mesh.sample(min(400000, max(2000, int(mesh.area / (0.3 * h) ** 2))), seed=0)
                surf_b = (Rg @ (surf.T / 1000)).T + pg
                surf_s = to_stl(surf_b)
                d, _ = cKDTree(surf_s).query(pts[inside], distance_upper_bound=CONTACT_MM + h)
                hit = np.zeros(len(pts), bool)
                hit[np.flatnonzero(inside)[d < CONTACT_MM + 0.5 * h]] = True
                contact |= hit
                groups[gname] = (hit, Rg @ (mesh.centroid / 1000) + pg)

    sole = np.zeros(len(pts), bool)
    if lowest_z(m, inst) - min(lowest_z(m, o) for o in ALL) < FLOOR_M:   # toca el suelo en la pose de referencia
        d = mujoco.MjData(m)
        mujoco.mj_kinematics(m, d)
        down = rot(d.xmat[b].reshape(3, 3).T @ np.array([0, 0, -1.0]))   # abajo del mundo, en ejes del STL
        depth = pts @ down
        sole = inside & (depth > depth[inside].max() - SOLE_MM - 0.5 * h)

    hanging = []                                                # vecinos que no estan junto a un eje: cuelgan de la pieza
    for gname, (mask, center) in groups.items():               # contacto con un servo o pieza junto a un eje: lo carga
        if mask.sum() < AXIS_MIN_ELEMENTS:
            continue
        dist = [np.linalg.norm(center - it[6]) for it in interfaces]
        if dist and min(dist) < JOINT_NEAR_M:
            interfaces[int(np.argmin(dist))][1] = interfaces[int(np.argmin(dist))][1] | mask
        elif m.geom_bodyid[m.geom(gname).id] == b and MASSES.get(gname, 0) > 0:
            hanging.append((gname, mask))
    interfaces = [tuple(it) for it in interfaces if it[1].sum() >= AXIS_MIN_ELEMENTS]
    groups = {g: (mask, np.linalg.norm(center - anchor)) for g, (mask, center) in groups.items()}

    masks = {"contacto": contact, "planta": sole, "todo": inside}
    for it in interfaces:
        masks[it[0]] = it[1]
    parent = [it for it in interfaces if it[4]]
    feet = [it for it in interfaces if it[5]]
    if parent:
        fixed = parent
    elif feet:
        fixed = feet
    elif interfaces:
        fixed = interfaces[:1]
    else:
        fixed = []
    loaded = [it for it in interfaces if all(it is not f for f in fixed)]
    note = []
    big = sorted([(dist, name, mask) for name, (mask, dist) in groups.items() if mask.sum() >= AXIS_MIN_ELEMENTS],
                 key=lambda t: t[0])
    if fixed:
        fijos = [{"mascara": it[0], "ejes": "xyz"} for it in fixed]
    elif big:                                                   # sin ejes: apoyo en el vecino mas cercano al ancla
        masks["contacto_apoyo"] = big[0][2]
        fijos = [{"mascara": "contacto_apoyo", "ejes": "xyz"}]
        note.append(f"ningun eje cruza la pieza: apoyo en el contacto con {big[0][1]}")
    else:
        return None, "sin ejes ni contactos: no hay donde apoyarla"
    if not loaded:
        rest = np.any([g[2] for g in big[1:]], 0) if len(big) > 1 else np.zeros(len(pts), bool)
        if not fixed and big:
            rest &= ~big[0][2]
        if sole.any():
            own = (series("fuerza", inst["body"], "propio"), series("par", inst["body"], "propio"))
            loaded = [("planta", sole, *own, False, False)]
            note.append("carga en la planta: la reaccion del suelo")
        elif fixed and contact.sum() >= AXIS_MIN_ELEMENTS and (contact & ~fixed[0][1]).sum() >= AXIS_MIN_ELEMENTS:
            masks["contacto_libre"] = contact & ~np.any([it[1] for it in fixed], 0)
            src = fixed[0]
            loaded = [("contacto_libre", masks["contacto_libre"], src[2], src[3], False, False)]
            note.append("carga del eje transmitida a las otras piezas por las superficies de contacto")
        elif not fixed and own_joint and rest.sum() >= AXIS_MIN_ELEMENTS:
            masks["contacto_carga"] = rest
            own = (series("fuerza", inst["body"], "propio"), series("par", inst["body"], "propio"))
            loaded = [("contacto_carga", rest, *own, False, False)]
            note.append("toda la carga de la articulacion del cuerpo pasa del apoyo a los otros contactos (conservador)")
    rings = hole_rings(path, h, origin, size, inside)
    masks["agujeros"] = rings
    if fixed or big:                                            # cada agujero libre lleva la carga del apoyo: debe seguir unido
        from scipy import ndimage
        used = np.any([it[1] for it in fixed + loaded] + [masks.get("contacto_apoyo", np.zeros(len(pts), bool))], 0)
        lab, n = ndimage.label((rings & ~used).reshape(g.nel, order="F"), np.ones((3, 3, 3)))
        lab = lab.ravel(order="F")
        if fixed:
            src = fixed[0][2]
        elif own_joint:
            src = series("fuerza", inst["body"], "propio")
        elif loaded:                                            # cuerpo sin articulacion (torso): la mayor carga que ya lleva
            src = loaded[0][2]
        else:                                                   # sin otra carga: peso propio con INERTIA_G
            src = np.full((1, 3), trimesh.load(path).volume * MATERIAL["densidad_g_cm3"] / 1e6 * G * INERTIA_G)
        big_rings = [k for k in range(1, n + 1) if (lab == k).sum() >= AXIS_MIN_ELEMENTS]
        for k in big_rings:                                     # la fuerza del apoyo repartida entre los agujeros libres
            masks[f"agujero_{k}"] = lab == k
            loaded.append((f"agujero_{k}", lab == k, src / len(big_rings), np.zeros((1, 3)), False, False))
        if big_rings:
            note.append(f"{len(big_rings)} agujeros o alojamientos libres: macizos a {HOLE_RING_MM} mm y con la fuerza "
                        "del apoyo repartida entre ellos")
    if fixed and loaded:                                        # peso de lo que cuelga (cabeza, mochila, servos) x 3 g
        used = np.any([it[1] for it in fixed + loaded], 0)
        for gname, mask in hanging:
            free = mask & ~used
            if free.sum() >= AXIS_MIN_ELEMENTS:
                masks["peso_" + gname.replace("/", "_")] = free
                w = np.full((1, 3), MASSES[gname] * G * INERTIA_G)
                loaded.append(("peso_" + gname.replace("/", "_"), free, w, np.zeros((1, 3)), False, False))
                note.append(f"peso de {gname} ({MASSES[gname] * 1000:.1f} g) x {INERTIA_G} g en su contacto")
    cases = []
    if loaded:
        F = {it[0]: np.percentile(np.abs(it[2]), PERCENTILE, 0) for it in loaded}
        T = {it[0]: np.percentile(np.abs(it[3]), PERCENTILE, 0) for it in loaded}
        fmax = max(v.max() for v in F.values())
        tmax = max(v.max() for v in T.values())
        for k, axis in enumerate("xyz"):
            if fmax > 0:
                cs = [{"mascara": r, "fuerza_N": [float(F[r][k]) if i == k else 0.0 for i in range(3)]}
                      for r in F if F[r][k] > 0.01 * fmax]
                if cs:
                    cases.append({"nombre": f"F{axis}", "cargas": cs})
            if tmax > 0:
                cs = [{"mascara": r, "par_Nm": [float(T[r][k]) if i == k else 0.0 for i in range(3)]}
                      for r in T if T[r][k] > 0.01 * tmax]
                if cs:
                    cases.append({"nombre": f"T{axis}", "cargas": cs})
    else:
        weight = trimesh.load(path).volume * MATERIAL["densidad_g_cm3"] / 1e6 * G * INERTIA_G
        cases = [{"nombre": f"inercia_{a}", "cargas": [{"mascara": "todo", "fuerza_N": [weight if i == k else 0.0 for i in range(3)]}]}
                 for k, a in enumerate("xyz")]
        note.append(f"sin otra carga: peso propio con {INERTIA_G} g en cada eje")
    solid_mask = contact | sole | rings | np.any([it[1] for it in interfaces] or [np.zeros(len(pts), bool)], 0)
    masks["macizo"] = solid_mask
    folder.mkdir(parents=True, exist_ok=True)
    npz = folder / f"mascaras_{name}.npz"
    np.savez_compressed(npz, **masks)
    cfg = {"nombre": name, "_notas": note, "_uso": f"{inst['geom']} en {inst['body']}",
           "_interfaces": {it[0]: int(it[1].sum()) for it in interfaces},
           "dominio_stl": {"archivo": str(path.relative_to(ROOT)), "origen_mm": [float(v) for v in origin]},
           "mascaras_npz": str(npz.relative_to(ROOT)), "tamano_mm": [float(v) for v in size], "voxel_mm": h,
           "material": MATERIAL, "fijos": fijos, "casos_carga": cases, "solido": [{"mascara": "macizo"}], "vacio": [],
           "fraccion_volumen": None, "penalizacion": 3.0, "radio_filtro_mm": max(1.0, 1.5 * h), "paso_maximo": 0.2,
           "iteraciones_max": 40, "tolerancia": 0.01, "umbral": 0.5, "seguridad": SAFETY}
    return cfg, solid_mask[inside].mean()


def lowest_z(m, inst):
    """Altura minima (m) de la pieza en el mundo con las articulaciones en 0."""
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    b = m.body(inst["body"]).id
    v = trimesh.load(ASSETS / inst["file"]).vertices / 1000
    return float((d.xmat[b].reshape(3, 3) @ (inst["R"] @ v.T + inst["pos"][:, None]) + d.xpos[b][:, None])[2].min())


def is_descendant(m, k, ancestor):
    while k:
        if k == ancestor:
            return True
        k = m.body_parentid[k]
    return False


def accept(report, checks):
    fs, orig = report["factor_seguridad"], report["original"]["factor_seguridad"]
    worst = min([fs] + [c["factor_seguridad"] for c in checks])
    worst_orig = min([orig] + [c["original"] for c in checks])
    need = min(SAFETY["factor_seguridad_minimo"], 0.9 * worst_orig)   # si la original no llega a 3: no empeorar > 10 %
    return report["piezas_sueltas"] == 0 and worst >= need, worst, need


def optimize_part(job):
    file, insts = job
    name = Path(file).stem
    folder = OUT / name
    log = []
    if file in MANUAL:
        while not (MANUAL[file] / "reporte.json").exists():  # el caso manual corre aparte
            time.sleep(60)
        shutil.copy(MANUAL[file] / f"{MANUAL[file].name}_montaje.stl", NEW / file)
        rep = json.loads((MANUAL[file] / "reporte.json").read_text())
        return dict(pieza=file, estado="optimizada (caso manual diseno/casos/cadera_izq.json)",
                    masa_original_g=rep["original"]["masa_g"], masa_nueva_g=rep["masa_g"],
                    factor_seguridad=rep["factor_seguridad"], factor_original=rep["original"]["factor_seguridad"])
    m = mujoco.MjModel.from_xml_path(str(XML))
    loads = dict(np.load(LOADS))
    h, origin, size, err = grid_for(ASSETS / file)
    built = []
    for i, inst in enumerate(insts):
        cfg, solid_frac = build_case(inst, m, loads, h, origin, size, f"{name}_uso{i}", folder)
        if cfg is None:
            log.append(f"uso {i}: {solid_frac}")
            continue
        built.append((inst, cfg, solid_frac))
    if not built:
        shutil.copy(ASSETS / file, NEW / file)
        return dict(pieza=file, estado="original: " + "; ".join(log))
    severity = lambda c: sum(abs(v) for case in c["casos_carga"] for ld in case["cargas"]
                             for v in ld.get("fuerza_N", []) + [1000 / 20 * t for t in ld.get("par_Nm", [])])
    built.sort(key=lambda t: -severity(t[1]))                     # el uso mas cargado manda; los otros se verifican
    inst, cfg, solid_frac = built[0]
    result = None
    for vf in sorted({max(v, round(solid_frac + 0.1, 2)) for v in FRACTIONS}):
        if vf >= 0.95:
            log.append(f"zonas macizas = {solid_frac:.0%} de la pieza: no queda que quitar")
            break
        cfg = dict(cfg, fraccion_volumen=vf, nombre=f"{name}_vf{int(vf * 100)}")
        case_path = folder / f"{cfg['nombre']}.json"
        case_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False))
        run = subprocess.run([sys.executable, str(Path(__file__).parent / "topologia.py"), str(case_path),
                              "--salida", str(folder / cfg["nombre"])], capture_output=True, text=True,
                             env={**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"})
        (folder / f"{cfg['nombre']}.log").write_text(run.stdout + run.stderr)
        if run.returncode:
            log.append(f"vf {vf}: fallo topologia.py, ver {cfg['nombre']}.log")
            continue
        report = json.loads((folder / cfg["nombre"] / "reporte.json").read_text())
        mesh = trimesh.load(folder / cfg["nombre"] / f"{cfg['nombre']}.stl")
        checks = []
        for other_inst, other_cfg, _ in built[1:]:                # mismos voxeles: verificar en los otros usos
            prob = tp.Problem(dict(other_cfg, fraccion_volumen=vf))
            _, rep = tp.check_design(prob, mesh)
            orig = tp.analyze(prob, (~prob.void).astype(float), 1.0)
            checks.append(dict(uso=other_cfg["_uso"], factor_seguridad=rep["factor_seguridad"], original=orig["factor_seguridad"]))
        ok, worst, need = accept(report, checks)
        log.append(f"vf {vf}: ahorro {report['ahorro_masa']:.0%}, FS {worst:.2f} (minimo {need:.2f}), sueltas {report['piezas_sueltas']}")
        if ok:
            result = (vf, report, checks)
            break
    if result is None:
        shutil.copy(ASSETS / file, NEW / file)
        return dict(pieza=file, estado="original: ninguna fraccion cumple", detalle=log)
    vf, report, checks = result
    new = trimesh.load(folder / f"{name}_vf{int(vf * 100)}" / f"{name}_vf{int(vf * 100)}_montaje.stl")
    old = trimesh.load(ASSETS / file)
    if old.is_watertight:                                       # zonas macizas y agujeros con la forma exacta de la original
        keep = keep_mesh(cfg, h, origin, size)
        new = trimesh.boolean.intersection([old, trimesh.boolean.union([new, keep], engine="manifold")], engine="manifold")
        assert new.is_watertight and 0 < new.volume <= old.volume * (1 + 1e-6), file
        report["masa_g"] = new.volume * MATERIAL["densidad_g_cm3"] / 1000
    new.export(NEW / file)
    return dict(pieza=file, estado="optimizada", voxel_mm=h, error_voxel=err, fraccion=vf, usos=len(built),
                notas=cfg["_notas"], interfaces=cfg["_interfaces"], masa_original_g=report["original"]["masa_g"],
                masa_nueva_g=report["masa_g"], factor_seguridad=report["factor_seguridad"],
                factor_original=report["original"]["factor_seguridad"], otros_usos=checks, detalle=log)


def mirror_of(path, done):
    """Si la STL es el espejo de una ya procesada: (archivo, eje, desplazamiento)."""
    a = trimesh.load(ASSETS / path)
    for other in done:
        b = trimesh.load(ASSETS / other)
        if abs(a.volume - b.volume) > 1e-3 * a.volume:
            continue
        for ax in range(3):
            M = np.eye(4)
            M[ax, ax] = -1
            mb = b.copy().apply_transform(M)
            shift = a.bounds[0] - mb.bounds[0]
            d = np.abs(trimesh.proximity.signed_distance(a, mb.apply_translation(shift).sample(2000, seed=0)))
            if d.max() < 0.01:
                return other, ax, shift
    return None


def main():
    global LOADS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cargas", type=Path, required=True)
    ap.add_argument("--procesos", type=int, required=True)
    ap.add_argument("--solo", nargs="+", help="reprocesar solo estas STL (rutas dentro de assets/); el resto del resumen se conserva")
    args = ap.parse_args()
    LOADS = args.cargas
    files = sorted({i["file"] for i in ALL})
    primary, mirrors = [], {}
    for f in files:
        mo = mirror_of(f, primary)
        if mo:
            mirrors[f] = mo
        else:
            primary.append(f)
    for f in files:
        (NEW / f).parent.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"{len(files)} STL: {len(primary)} se optimizan, {len(mirrors)} son espejos", flush=True)
    jobs = [(f, [i for i in ALL if i["file"] == f]) for f in primary if not args.solo or f in args.solo]
    assert not args.solo or len(jobs) == len(args.solo), "alguna STL de --solo no existe o es un espejo"
    results = []
    if args.solo:                                              # conservar lo ya hecho; los espejos se rehacen abajo
        done = {j[0] for j in jobs} | set(mirrors)
        results = [r for r in json.loads((OUT / "resumen.json").read_text()) if r["pieza"] not in done]
    with Pool(args.procesos, initializer=_init, initargs=(LOADS,)) as pool:
        for r in pool.imap_unordered(optimize_part, jobs):
            results.append(r)
            print(json.dumps(r, ensure_ascii=False), flush=True)
            (OUT / "resumen.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
    for f, (src, ax, shift) in mirrors.items():
        M = np.eye(4)
        M[ax, ax] = -1
        mesh = trimesh.load(NEW / src).apply_transform(M).apply_translation(shift)
        assert mesh.volume > 0 and mesh.is_watertight
        mesh.export(NEW / f)
        base = next(r for r in results if r["pieza"] == src)
        results.append(dict(pieza=f, estado=f"espejo de {src} en el eje {'xyz'[ax]}", base=base["estado"]))
    (OUT / "resumen.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print("listo", flush=True)


def _init(loads):
    global LOADS
    LOADS = loads


ALL = instances()
MASSES = {g.get("name"): float(g.get("mass", 0)) for g in ET.parse(XML).getroot().iter("geom")}
LOADS = None

if __name__ == "__main__":
    main()
