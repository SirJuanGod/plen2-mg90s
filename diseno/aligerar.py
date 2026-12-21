"""Aligera las piezas con agujeros hexagonales y octogonales y las guarda en assets/stl-new/ (las originales no cambian).

    python diseno/aligerar.py --cargas diseno/resultados/cargas.npz --procesos 3

En cada placa plana de la pieza (paredes de hasta PLATE_MAX_MM) se abren agujeros pasantes en panal: hexagonos en una
red triangular u octogonos en una red cuadrada, lo que quite mas material. Quedan intactas, con un margen:
  - los servos: el eje, su resalte y el cuerno (posiciones del generador original, stl-mg90s/build.py en el
    historial de git) mas SERVO_MARGIN_MM; las paredes de la jaula se perforan dejando borde para sujetarlo;
  - los cables: cada guia y la franja por donde la cinta recorre la pieza, mas CABLE_MARGIN_MM;
  - los tornillos, cuernos, pasos de cable y ranuras: todo agujero de hasta SMALL_HOLE_MM mas HOLE_RING_MM;
  - los ejes de las articulaciones (cilindros de optimizar_todo.py).
Cada pieza se verifica con las cargas de MuJoCo en todos sus usos (mismo caso que optimizar_todo.py). Si no cumple el
factor de seguridad, se prueba con paredes entre agujeros mas gruesas; si tampoco, se copia la original.
"""
import argparse
import json
import shutil
import types
from multiprocessing import Pool
from pathlib import Path

import mujoco
import numpy as np
import trimesh
from scipy import ndimage
from skimage.draw import polygon as raster

import optimizar_todo as ot
from optimizar_todo import ASSETS, NEW, tp

OUT = Path(__file__).parent / "resultados" / "aligerado"
FINE_MM = 0.25                        # voxel para placas y zonas intocables
PLATE_MAX_MM = 6.0                    # columnas mas gruesas no son placa: no se perforan
WEBS_MM = (2.0, 3.0, 4.0)             # pared entre agujeros y hasta el borde; se engruesa si no cumple el factor
RADII_MM = (6.0, 5.0, 4.0, 3.0, 2.5)  # radio del poligono (al vertice)
MIN_HOLE_MM = 3.0                     # ancho minimo de un agujero (entre caras)
SERVO_MARGIN_MM = 3.0
CABLE_MARGIN_MM = 2.0
SMALL_HOLE_MM = 8.0                   # agujeros de hasta este ancho se rodean de material; mas anchos son alojamientos

# --- Del generador de las piezas MG90S (git show e6f4a45^:stl-mg90s/build.py). Medidas en mm de la STL original ---
LENGTH, WIDTH, BOSS_H, SHAFT_END = 22.8, 12.2, 28.5, 6.0
H, W, R_, HEEL, A = 4.5, 0.7, 0.9, 16, 4.2
bracket = {0: [(-8, H / 2), (8, H / 2)], 1: [(-2.7, R_)]}
STRETCH = {
    "servo_box": {0: [(9, H)], 1: [(2.4, W), (11.2, W), (14, W), (22.8, W)], 2: [(9, H)]},
    "servo_box_mirror": {0: [(19.2, H)], 1: [(2.4, W), (11.2, W), (14, W), (22.8, W)], 2: [(9, H)]},
    "knee_left": {0: [(23.6, W), (32.4, W)], 1: [(-16, H)]}, "knee_right": {0: [(23.6, W), (32.4, W)], 1: [(-16, H)]},
    "arm": {0: [(2.2, .6), (45.7, .6)], 2: [(12, H)]},
    "body": {0: [(60, H)], 1: [(22, W), (31.1, W)], 2: [(26, H), (50.7, H)]},
}
SERVOS = {                            # (eje en la base del servo, hacia donde sale el eje, hacia donde va el cuerpo)
    "servo_box": [((24.5, 6.8, 19.7), "-x", "-z"), ((19.7, 18.4, 24.5), "-z", "-x")],
    "servo_box_mirror": [((3.7, 6.8, 19.7), "+x", "-z"), ((8.5, 18.4, 24.5), "-z", "+x")],
    "knee_left": [((28, -29.2, -.5), "+y", "+z")], "knee_right": [((28, -29.2, 40.5), "+y", "-z")],
    "arm": [((42.3, 8.8, 24), "-z", "-x"), ((5.6, 8.8, 24), "-z", "+x")],
    "body": [((27.2, 26.57, 31.5), "-z", "+x"), ((27.2, 26.57, 45.2), "+z", "+x"),
             ((49, 26.57, 17.55), "+x", "+z"), ((49, 26.57, 59.17), "+x", "-z")],
}
CABLE_W, CABLE_T = 4.6, 1.3
GUIDES = {                            # (punto en la superficie ya ensanchada, hacia fuera, direccion del cable, capas, columnas)
    "shin": [((9, 9.15, H), "+z", "+x", 2, 1), ((-9, 9.15, H), "+z", "+x", 2, 1)],
    "knee_left": [((8, -33.1, 0), "-y", "+x", 3, 1)], "knee_right": [((8, -33.1, 40), "-y", "+x", 3, 1)],
    "servo_box": [((30.3, 7, 8), "+x", "+y", 3, 2)], "servo_box_mirror": [((2.4, 7, 8), "-x", "+y", 3, 2)],
    "arm": [((x, y, 26), n, "+x", 1, 1) for x in (19, 37) for y, n in ((0, "-y"), (17.6, "+y"))],
}


def moved(part, p):
    out = np.array(p, float)
    for axis, planes in STRETCH.get(part, {}).items():
        out[axis] += sum(d * (p[axis] > q) for q, d in planes)
    return out


def direction(code):
    v = np.zeros(3)
    v["xyz".index(code[1])] = 1.0 if code[0] == "+" else -1.0
    return v


def local(pts, at, z, x):
    """Coordenadas de los puntos en un marco con origen at, eje x y eje z."""
    return (pts - at) @ np.stack([x, np.cross(z, x), z], 1)


def keep_out(part, pts):
    """Servos y cables de la pieza: puntos (mm de la STL) que no se pueden perforar."""
    keep = np.zeros(len(pts), bool)
    m = SERVO_MARGIN_MM
    for at, shaft, body in SERVOS.get(part, []):
        q = local(pts, moved(part, at), direction(shaft), direction(body))
        keep |= (np.hypot(q[:, 0], q[:, 1]) < SHAFT_END + m) & (q[:, 2] > -m) & (q[:, 2] < BOSS_H + 5 + m)   # eje, resalte y cuerno
    for at, out, along, layers, columns in GUIDES.get(part, []):
        q = local(pts, np.array(at, float), direction(out), direction(along))
        half, top = CABLE_W * columns / 2 + 1.4, .6 + CABLE_T * layers + 1.5
        keep |= (np.abs(q[:, 1]) < half + CABLE_MARGIN_MM) & (q[:, 2] > -3 - CABLE_MARGIN_MM) & (q[:, 2] < top + CABLE_MARGIN_MM)
    return keep


def shapes(R, web):
    """(nombre, vertices del poligono centrado, vectores de la red) con 'web' mm de pared entre vecinos."""
    hexa = R * np.cos(np.pi / 6)
    d = 2 * hexa + web
    yield "hexagonos", R * np.stack([np.cos(t := np.pi / 6 + np.arange(6) * np.pi / 3), np.sin(t)], 1), \
        np.array([[d, 0], [d / 2, d * np.sqrt(3) / 2]]), 2 * hexa
    octa = R * np.cos(np.pi / 8)
    d = 2 * octa + web
    yield "octogonos", R * np.stack([np.cos(t := np.pi / 8 + np.arange(8) * np.pi / 4), np.sin(t)], 1), \
        np.array([[d, 0], [0, d]]), 2 * octa


def tile(dist_mm, comp, hf, web):
    """Mejor patron para una placa: lista de poligonos (en pixeles) que caben a 'web' mm de todo lo intocable."""
    ii, jj = np.nonzero(comp)
    c = np.array([ii.mean(), jj.mean()])
    best = (0.0, "", [])
    for R in RADII_MM:
        for name, poly, basis, width in shapes(R, web):
            if width < MIN_HOLE_MM:
                continue
            poly, basis = poly / hf, basis / hf
            n = int(max(comp.shape) / basis[0, 0]) + 2
            found = []
            for a in range(-n, n + 1):
                for b in range(-n, n + 1):
                    p = c + a * basis[0] + b * basis[1]
                    if not (ii.min() <= p[0] <= ii.max() and jj.min() <= p[1] <= jj.max()):
                        continue
                    rr, cc = raster(p[0] + poly[:, 0], p[1] + poly[:, 1], comp.shape)
                    if len(rr) and np.all(dist_mm[rr, cc] >= web) and comp[rr, cc].all():
                        found.append(p + poly)
            area = len(found) * 0.5 * abs((poly[:, 0] * np.roll(poly[:, 1], -1) - poly[:, 1] * np.roll(poly[:, 0], -1)).sum())
            if area > best[0]:
                best = (area, name, found)
    return best


def holes_for(part, mesh, keep_case, h, origin, size, web):
    """Prismas que hay que restar (mm de la STL) y el resumen del patron por placa."""
    r = int(round(h / FINE_MM))
    hf = h / r
    nel = np.round(np.asarray(size) / h).astype(int) * r
    solid = tp.inside_grid(mesh.copy().apply_translation(origin), types.SimpleNamespace(h=hf, nel=nel)).reshape(nel, order="F")
    keep = np.repeat(np.repeat(np.repeat(keep_case.reshape(nel // r, order="F"), r, 0), r, 1), r, 2)
    plane_holes = np.zeros_like(solid)                         # vacio rodeado de material en algun corte x, y o z
    for ax in range(3):
        st = np.zeros((3, 3, 3), bool)
        idx = [slice(None)] * 3
        idx[ax] = 1
        st[tuple(idx)] = ndimage.generate_binary_structure(2, 1)
        plane_holes |= ndimage.binary_fill_holes(solid, st) & ~solid
    lab, n = ndimage.label(plane_holes)
    if n:                                                      # solo los chicos: tornillos, cuernos, pasos de cable
        inscribed = ndimage.maximum(ndimage.distance_transform_edt(plane_holes) * hf, lab, np.arange(1, n + 1))
        small = np.isin(lab, 1 + np.flatnonzero(inscribed <= SMALL_HOLE_MM / 2))
        if small.any():
            keep |= solid & (ndimage.distance_transform_edt(~small) * hf <= ot.HOLE_RING_MM)
    idx = np.stack(np.meshgrid(*[np.arange(n) for n in nel], indexing="ij"), -1).reshape(-1, 3)
    keep |= keep_out(part, (idx + 0.5) * hf - origin).reshape(nel)
    prisms, plan = [], []
    line = np.zeros((3, 3, 3), bool)
    line[1, 1, :] = True                                       # tramos a lo largo del ultimo eje
    e = 2                                                      # el prisma sobresale 2 voxeles de cada cara de la pared
    min_side = MIN_HOLE_MM + 2 * web
    for ax in range(3):
        S, K = np.moveaxis(solid, ax, -1), np.moveaxis(keep, ax, -1)
        run, nrun = ndimage.label(S, line)                     # cada tramo de material de una columna
        size_mm = np.bincount(run.ravel(), minlength=nrun + 1) * hf
        touched = np.bincount(run[K & S], minlength=nrun + 1) > 0
        thin = S & (size_mm[run] <= PLATE_MAX_MM) & ~touched[run]   # paredes delgadas sin nada intocable
        wall, nwall = ndimage.label(thin, np.ones((3, 3, 3)))
        uv = [a for a in range(3) if a != ax]
        for c, box in enumerate(ndimage.find_objects(wall), 1):
            if box is None or min(box[0].stop - box[0].start, box[1].stop - box[1].start) * hf < min_side:
                continue
            k0, k1 = max(box[2].start - e, 0), min(box[2].stop + e, S.shape[2])
            win = (box[0], box[1], slice(k0, k1))
            Tc = wall[win] == c
            single = (Tc[..., 0].astype(int) + (Tc[..., 1:] & ~Tc[..., :-1]).sum(-1)) == 1
            alone = ~(S[win] & ~Tc).any(-1)                    # el prisma no toca otra pieza de la columna
            allowed = np.zeros(S.shape[:2], bool)
            allowed[box[:2]] = single & alone
            dist = ndimage.distance_transform_edt(allowed) * hf
            lab, n = ndimage.label(dist >= web)
            for q in range(1, n + 1):
                area, name, polys = tile(dist, lab == q, hf, web)
                if not polys:
                    continue
                plan.append(f"{'xyz'[ax]}: {len(polys)} {name}")
                for p in polys:
                    mm = (p + 0.5) * hf - origin[uv]
                    pts = np.zeros((2 * len(mm), 3))
                    pts[:, uv] = np.vstack([mm, mm])
                    pts[:, ax] = np.repeat([k0 * hf - origin[ax], k1 * hf - origin[ax]], len(mm))
                    prisms.append(trimesh.convex.convex_hull(pts))
    return prisms, plan


def lighten(job):
    file, insts = job
    name = Path(file).stem
    folder = OUT / name
    m = mujoco.MjModel.from_xml_path(str(ot.XML))
    loads = dict(np.load(LOADS))
    mesh = trimesh.load(ASSETS / file)
    if not mesh.is_watertight:
        mesh.merge_vertices()
        trimesh.repair.fill_holes(mesh)
        if not mesh.is_watertight:
            shutil.copy(ASSETS / file, NEW / file)
            return dict(pieza=file, estado="original: la STL no es cerrada, no se puede restar con exactitud")
    h, origin, size, _ = ot.grid_for(ASSETS / file)
    built = []
    for i, inst in enumerate(insts):
        cfg, _ = ot.build_case(inst, m, loads, h, origin, size, f"{name}_uso{i}", folder)
        if cfg is not None:
            built.append(cfg)
    if not built:
        shutil.copy(ASSETS / file, NEW / file)
        return dict(pieza=file, estado="original: sin apoyos para verificarla")
    # ejes; los agujeros se buscan en holes_for con voxel fino; las caras que solo apoyan en un servo o en el suelo si se perforan
    keep_case = np.any([v for c in built for k, v in np.load(ot.ROOT / c["mascaras_npz"]).items()
                        if k.startswith("eje_")] or [np.zeros(int(np.prod(np.round(np.asarray(size) / h))), bool)], 0)
    log = []
    for web in WEBS_MM:
        prisms, plan = holes_for(name, mesh, keep_case, h, origin, size, web)
        if not prisms:
            log.append(f"pared {web} mm: ninguna placa libre donde quepa un agujero")
            break
        new = trimesh.boolean.difference([mesh] + prisms, engine="manifold")
        assert new.is_watertight and 0 < new.volume < mesh.volume, file
        checks = []
        for cfg in built:
            prob = tp.Problem(dict(cfg, fraccion_volumen=0.5))
            try:
                _, rep = tp.check_design(prob, new.copy().apply_translation(origin))   # malla del caso = STL + origin
                orig = tp.analyze(prob, (~prob.void).astype(float), 1.0)
            except AssertionError as err:                      # solver sin converger: sin verificacion no se aligera
                shutil.copy(ASSETS / file, NEW / file)
                return dict(pieza=file, estado=f"original: no se pudo verificar ({err})", detalle=log)
            checks.append(dict(uso=cfg["_uso"], factor_seguridad=rep["factor_seguridad"], original=orig["factor_seguridad"],
                               piezas_sueltas=rep["piezas_sueltas"]))
        head = dict(checks[0], original={"factor_seguridad": checks[0]["original"]})
        ok, worst, need = ot.accept(head, checks[1:])
        saving = 1 - new.volume / mesh.volume
        log.append(f"pared {web} mm: {len(prisms)} agujeros, ahorro {saving:.0%}, FS {worst:.2f} (minimo {need:.2f}), "
                   f"sueltas {head['piezas_sueltas']}")
        if ok:
            new.export(NEW / file)
            return dict(pieza=file, estado="aligerada", pared_mm=web, agujeros=len(prisms), placas=plan,
                        masa_original_g=mesh.volume * ot.MATERIAL["densidad_g_cm3"] / 1000,
                        masa_nueva_g=new.volume * ot.MATERIAL["densidad_g_cm3"] / 1000, ahorro=saving,
                        factor_seguridad=worst, usos=checks, detalle=log)
    shutil.copy(ASSETS / file, NEW / file)
    return dict(pieza=file, estado="original: ningun patron cumple", detalle=log)


def _init(loads):
    global LOADS
    LOADS = loads


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cargas", type=Path, required=True)
    ap.add_argument("--procesos", type=int, required=True)
    ap.add_argument("--solo", nargs="+", help="solo estas STL (rutas dentro de assets/), sin espejos ni resumen")
    args = ap.parse_args()
    files = sorted({i["file"] for i in ot.ALL})
    primary, mirrors = [], {}
    for f in files:
        mo = ot.mirror_of(f, primary)
        if mo:
            mirrors[f] = mo
        else:
            primary.append(f)
    for f in files:
        (NEW / f).parent.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(f, [i for i in ot.ALL if i["file"] == f]) for f in primary if not args.solo or f in args.solo]
    results = []
    with Pool(args.procesos, initializer=_init, initargs=(args.cargas,)) as pool:
        for r in pool.imap_unordered(lighten, jobs):
            results.append(r)
            print(json.dumps(r, ensure_ascii=False), flush=True)
    if args.solo:
        return
    for f, (src, ax, shift) in mirrors.items():
        M = np.eye(4)
        M[ax, ax] = -1
        mesh = trimesh.load(NEW / src).apply_transform(M).apply_translation(shift)
        assert mesh.volume > 0 and mesh.is_watertight
        mesh.export(NEW / f)
        results.append(dict(pieza=f, estado=f"espejo de {src} en el eje {'xyz'[ax]}"))
    (OUT / "resumen.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print("listo", flush=True)


LOADS = None
if __name__ == "__main__":
    main()
