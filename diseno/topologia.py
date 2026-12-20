"""Optimizacion topologica 3D por densidad (SIMP) con filtro de densidad y criterio de optimalidad.

Basado en Andreassen et al. (2011) "Efficient topology optimization in MATLAB using 88 lines of code"
y su extension 3D de Liu y Tovar (2014). Elementos hexaedricos de 8 nodos, unidades mm, N y MPa.

    python diseno/topologia.py diseno/casos/mensula.json
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

import pyamg

DIRECT_MAX_DOF = 150000                                        # SuperLU: 25k gdl en 1.4 s; por encima, gradiente conjugado con multimalla
CG_TOL = 1e-8                                                  # residuo relativo del gradiente conjugado
E_MIN_RATIO = 1e-6                                             # rigidez del vacio: con 1e-9 el gradiente conjugado no converge
GAUSS = np.array([-1, 1]) / np.sqrt(3)
CORNERS = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                    [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]])


def elasticity(E, nu):
    """Matriz constitutiva isotropa 6x6 (orden xx, yy, zz, yz, xz, xy), en MPa."""
    lam, mu = E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))
    D = np.zeros((6, 6))
    D[:3, :3] = lam
    D[np.arange(3), np.arange(3)] += 2 * mu
    D[np.arange(3, 6), np.arange(3, 6)] = mu
    return D


def strain_matrix(xi, h):
    """Matriz B (6x24) del hexaedro de lado h en el punto natural xi."""
    dN = np.empty((8, 3))
    for a, c in enumerate(CORNERS):
        for d in range(3):
            o = [1 + c[e] * xi[e] for e in range(3)]
            o[d] = c[d]
            dN[a, d] = o[0] * o[1] * o[2] / 8
    dN *= 2 / h                                                # jacobiano de un cubo: h/2 en cada eje
    B = np.zeros((6, 24))
    for a in range(8):
        x, y, z = dN[a]
        B[:, 3 * a:3 * a + 3] = [[x, 0, 0], [0, y, 0], [0, 0, z], [0, z, y], [z, 0, x], [y, x, 0]]
    return B


def element_stiffness(D, h):
    """Rigidez 24x24 con cuadratura de Gauss 2x2x2, en N/mm."""
    KE = np.zeros((24, 24))
    for xi in np.array(np.meshgrid(GAUSS, GAUSS, GAUSS)).reshape(3, -1).T:
        B = strain_matrix(xi, h)
        KE += B.T @ D @ B * (h / 2) ** 3
    assert np.allclose(KE, KE.T)
    return KE


class Grid:
    """Malla regular: nel = (nx, ny, nz) elementos de lado h mm; elemento (i, j, k) ocupa [i, i+1]*h..."""

    def __init__(self, size_mm, h):
        nel = np.round(np.asarray(size_mm, float) / h).astype(int)
        assert np.allclose(nel * h, size_mm), f"el tamano {size_mm} no es multiplo del voxel {h}"
        self.nel, self.h = nel, h
        self.nnode = nel + 1
        i, j, k = np.meshgrid(*[np.arange(n) for n in nel], indexing="ij")
        ijk = np.stack([i.ravel(order="F"), j.ravel(order="F"), k.ravel(order="F")], -1)
        self.centers = (ijk + 0.5) * h                         # orden de elementos: x mas rapido (Fortran)
        corners = ijk[:, None, :] + (CORNERS[None] + 1) // 2
        nodes = corners[..., 0] + self.nnode[0] * (corners[..., 1] + self.nnode[1] * corners[..., 2])
        self.edof = (3 * nodes[..., None] + np.arange(3)).reshape(len(ijk), 24)
        self.ndof = 3 * self.nnode.prod()
        n = np.arange(self.nnode.prod())
        self.node_xyz = np.stack([n % self.nnode[0], n // self.nnode[0] % self.nnode[1],
                                  n // (self.nnode[0] * self.nnode[1])], -1) * h

    def nodes_in(self, box, active=None):
        lo, hi = np.asarray(box, float)
        inside = np.all((self.node_xyz >= lo - 1e-9) & (self.node_xyz <= hi + 1e-9), -1)
        if active is not None:
            inside &= active                                   # solo nodos que tocan material
        assert inside.any(), f"ningun nodo dentro de la caja {box}"
        return np.flatnonzero(inside)

    def load_weights(self, nodes):
        """Pesos de la regla del trapecio: reparto consistente de una carga uniforme sobre linea, cara o volumen."""
        xyz = self.node_xyz[nodes]
        lo, hi = xyz.min(0), xyz.max(0)
        w = np.prod(np.where(hi > lo, np.where((xyz == lo) | (xyz == hi), 1.0, 2.0), 1.0), -1)
        return w / w.sum()

    def elements_in(self, box):
        lo, hi = np.asarray(box, float)
        return np.all((self.centers >= lo) & (self.centers <= hi), -1)

    def as_volume(self, x):
        return x.reshape(self.nel, order="F")


def density_filter(grid, radius_mm):
    """Filtro lineal con peso max(0, r - d): fija el tamano minimo de pieza en torno a 2r."""
    r = radius_mm / grid.h
    reach = int(np.ceil(r)) - 1
    vol = np.arange(grid.nel.prod()).reshape(grid.nel, order="F")
    rows, cols, vals = [], [], []
    for d in np.array(np.meshgrid(*[np.arange(-reach, reach + 1)] * 3)).reshape(3, -1).T:
        w = r - np.linalg.norm(d)
        if w <= 0:
            continue
        src = [slice(max(0, -o), n - max(0, o)) for o, n in zip(d, grid.nel)]   # vecino src + d dentro
        dst = [slice(s.start + o, s.stop + o) for s, o in zip(src, d)]
        rows.append(vol[tuple(src)].ravel())
        cols.append(vol[tuple(dst)].ravel())
        vals.append(np.full(rows[-1].size, w))
    H = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(grid.nel.prod(),) * 2)
    return H, np.asarray(H.sum(1)).ravel()


class Problem:
    def __init__(self, cfg):
        self.cfg = cfg
        self.grid = g = Grid(cfg["tamano_mm"], cfg["voxel_mm"])
        mat = cfg["material"]
        self.E, self.D = mat["E_MPa"], elasticity(mat["E_MPa"], mat["nu"])
        self.KE = element_stiffness(self.D, g.h)
        n = g.nel.prod()
        self.solid = np.zeros(n, bool)
        self.void = np.zeros(n, bool)
        self.masks = dict(np.load(Path(__file__).parent.parent / cfg["mascaras_npz"])) if "mascaras_npz" in cfg else {}
        if "dominio_stl" in cfg:                               # disenar solo dentro de una pieza existente
            dom = cfg["dominio_stl"]
            import trimesh
            part = trimesh.load(Path(__file__).parent.parent / dom["archivo"])
            self.void |= ~inside_grid(part.apply_translation(dom["origen_mm"]), g)
        for region in cfg["solido"]:
            self.solid |= self.region_elements(region)
        for region in cfg["vacio"]:
            self.void |= self.region_elements(region)
        self.solid &= ~self.void if "dominio_stl" in cfg else True   # las zonas macizas no salen de la pieza
        assert not (self.solid & self.void).any(), "una zona es solida y vacia a la vez"
        active = np.zeros(g.nnode.prod(), bool)                # nodos de algun elemento no vacio
        active[(g.edof[~self.void, ::3] // 3).ravel()] = True
        self.islands = self._drop_floating(active)             # material sin camino a un apoyo: sistema singular
        if self.islands:
            active[:] = False
            active[(g.edof[~self.void, ::3] // 3).ravel()] = True
        cases = cfg.get("casos_carga", [{"nombre": "unico", "cargas": cfg.get("cargas")}])
        self.case_names = [c["nombre"] for c in cases]
        self.F = np.zeros((g.ndof, len(cases)))
        for i, case in enumerate(cases):
            for load in case["cargas"]:
                nodes = self.region_nodes(load, active)
                if "par_Nm" in load:                           # par puro: f_i = T x r_i / sum |r_perp|^2, fuerza neta nula
                    T = np.asarray(load["par_Nm"], float) * 1000           # N*m -> N*mm
                    axis = T / np.linalg.norm(T)
                    r = g.node_xyz[nodes] - g.node_xyz[nodes].mean(0)      # desde el centroide de los nodos cargados
                    r -= np.outer(r @ axis, axis)                          # componente perpendicular al eje
                    f = np.cross(T, r) / (r ** 2).sum()
                    assert np.allclose(np.cross(r, f).sum(0), T) and np.allclose(f.sum(0), 0, atol=1e-9)
                else:
                    w = g.load_weights(nodes) if "caja_mm" in load else np.full(len(nodes), 1 / len(nodes))
                    f = np.outer(w, load["fuerza_N"])
                self.F[3 * nodes[:, None] + np.arange(3), i] += f
        fixed = [3 * np.flatnonzero(~active)[:, None] + np.arange(3)]   # nodos sin material: fuera del sistema
        for fix in cfg["fijos"]:
            nodes = self.region_nodes(fix, active)
            fixed += [(3 * nodes + "xyz".index(a))[:, None] for a in fix["ejes"]]
        self.fixed = np.unique(np.concatenate([f.ravel() for f in fixed]))
        self.free = np.setdiff1d(np.arange(g.ndof), self.fixed)
        xyz = np.repeat(g.node_xyz - g.node_xyz.mean(0), 3, 0)   # modos de cuerpo rigido para la multimalla
        axis = np.tile(np.arange(3), len(g.node_xyz))
        modes = np.zeros((g.ndof, 6))
        modes[np.arange(g.ndof), axis] = 1
        for m, (a, b) in enumerate(((0, 1), (1, 2), (0, 2))):    # giro en el plano (a, b)
            modes[axis == a, 3 + m] = -xyz[axis == a, b]
            modes[axis == b, 3 + m] = xyz[axis == b, a]
        self.rigid_modes, self.last = modes[self.free], None
        self.act = np.flatnonzero(~self.void)                  # solo se ensamblan los elementos con material posible
        e = g.edof[self.act]
        self.iK, self.jK = np.kron(e, np.ones((24, 1), int)).ravel(), np.kron(e, np.ones((1, 24), int)).ravel()

    def _drop_floating(self, active):
        """Pasa a vacio las partes del dominio que no tocan ningun apoyo; devuelve cuantos elementos quito."""
        from scipy.ndimage import label
        g = self.grid
        lab = label(g.as_volume(~self.void), structure=np.ones((3, 3, 3)))[0].ravel(order="F")
        fixed = np.zeros(g.nnode.prod(), bool)
        for fix in self.cfg["fijos"]:
            fixed[self.region_nodes(fix, active)] = True
        touching = fixed[g.edof[:, ::3] // 3].any(1) & ~self.void
        drop = ~self.void & ~np.isin(lab, np.unique(lab[touching]))
        self.void |= drop
        self.solid &= ~self.void
        return int(drop.sum())

    def region_elements(self, region):
        """Una region es una caja [[lo], [hi]] / {"caja_mm": ...} o {"mascara": nombre} del archivo mascaras_npz."""
        if isinstance(region, dict) and "mascara" in region:
            mask = self.masks[region["mascara"]].astype(bool)
            assert mask.shape == (self.grid.nel.prod(),), f"mascara {region['mascara']} de otro tamano"
            return mask
        return self.grid.elements_in(region["caja_mm"] if isinstance(region, dict) else region)

    def region_nodes(self, region, active):
        if "caja_mm" in region:
            return self.grid.nodes_in(region["caja_mm"], active)
        nodes = np.zeros(self.grid.nnode.prod(), bool)
        nodes[(self.grid.edof[self.region_elements(region), ::3] // 3).ravel()] = True
        nodes &= active
        assert nodes.any(), f"la region {region} no toca material"
        return np.flatnonzero(nodes)

    def solve(self, x, p):
        """Desplazamientos (mm), uno por caso de carga en columnas, para densidades x con modulo E_min + x^p (E - E_min)."""
        stiff = self.E * (E_MIN_RATIO + x ** p * (1 - E_MIN_RATIO))
        K = sp.csr_matrix(((self.KE.ravel()[None] * (stiff[self.act] / self.E)[:, None]).ravel(), (self.iK, self.jK)),
                          shape=(self.grid.ndof,) * 2)[self.free][:, self.free]
        f = self.F[self.free]
        if len(f) < DIRECT_MAX_DOF:
            sol = spsolve(K.tocsc(), f).reshape(f.shape)          # spsolve aplana una sola columna
        else:                                                  # gradiente conjugado con multimalla algebraica
            ml = pyamg.smoothed_aggregation_solver(K, B=self.rigid_modes, symmetry="symmetric")
            sol = np.zeros_like(f)
            for i in range(f.shape[1]):
                residuals = []
                x0 = None if self.last is None else self.last[:, i]
                sol[:, i] = ml.solve(f[:, i], x0=x0, tol=CG_TOL, accel="cg", maxiter=10000, residuals=residuals)
                assert residuals[-1] <= CG_TOL * np.linalg.norm(f[:, i]) * 1.01, f"el solver no convergio: {residuals[-1]:.2e}"
            self.last = sol
        u = np.zeros((self.grid.ndof, f.shape[1]))
        u[self.free] = sol
        assert np.all(np.isfinite(u)), "la solucion tiene valores no finitos: revise apoyos y cargas"
        return u, stiff

    def von_mises(self, u, stiff):
        """Tension de von Mises en el centro de cada elemento, en MPa: la peor de los casos de carga."""
        B = strain_matrix(np.zeros(3), self.grid.h)
        worst = 0
        for i in range(u.shape[1]):
            sigma = (u[self.grid.edof, i] @ B.T @ self.D.T) * (stiff / self.E)[:, None]
            sx, sy, sz, tyz, txz, txy = sigma.T
            worst = np.maximum(worst, np.sqrt(0.5 * ((sx - sy) ** 2 + (sy - sz) ** 2 + (sz - sx) ** 2)
                                                 + 3 * (tyz ** 2 + txz ** 2 + txy ** 2)))
        return worst


def optimize(prob, log):
    cfg, g = prob.cfg, prob.grid
    vf, p, move = cfg["fraccion_volumen"], cfg["penalizacion"], cfg["paso_maximo"]
    H, Hs = density_filter(g, cfg["radio_filtro_mm"])
    dom = ~prob.void                                           # la fraccion de volumen cuenta solo el dominio
    H = H @ sp.diags(dom.astype(float))                        # el vacio no promedia: las paredes no se adelgazan en el borde
    Hs = np.asarray(H.sum(1)).ravel()
    Hs[Hs == 0] = 1                                            # elementos rodeados de vacio: quedan en 0 de todos modos
    n = g.nel.prod()
    x = np.full(n, vf)
    x[prob.solid], x[prob.void] = 1, 0
    phys = x.copy()
    history = []
    for it in range(cfg["iteraciones_max"]):
        u, _ = prob.solve(phys, p)
        ue = u[g.edof[prob.act]]                               # (elementos con material posible, 24, casos)
        ce = np.zeros(n)
        ce[prob.act] = np.einsum("ijc,jk,ikc->i", ue, prob.KE, ue)   # energia con material solido, sumada sobre los casos
        compliance = float(((E_MIN_RATIO + phys ** p * (1 - E_MIN_RATIO)) * ce).sum())
        dc = -p * phys ** (p - 1) * (1 - E_MIN_RATIO) * ce
        dc = H.T @ (dom * dc / Hs)                             # regla de la cadena del filtro de densidad
        dv = H.T @ (dom / Hs)
        dv[~dom] = 1                                           # fuera del dominio dv = 0; esos elementos quedan en 0
        lo, hi = 0.0, 1e9
        while (hi - lo) / (hi + lo) > 1e-4:                    # biseccion del multiplicador de volumen
            lmid = (lo + hi) / 2
            new = np.clip(x * np.sqrt(np.maximum(-dc, 0) / dv / lmid), x - move, x + move).clip(0, 1)
            new[prob.solid], new[prob.void] = 1, 0
            new_phys = (H @ new) / Hs
            new_phys[prob.solid], new_phys[prob.void] = 1, 0
            lo, hi = (lmid, hi) if new_phys[dom].mean() > vf else (lo, lmid)
        change = float(np.abs(new - x).max())
        x, phys = new, new_phys
        history.append((it, compliance, float(phys[dom].mean()), change))
        log(f"it {it:3d}  flexibilidad {compliance:10.4f} N*mm  volumen {phys[dom].mean():.3f}  cambio {change:.3f}")
        if change < cfg["tolerancia"]:
            break
    return phys, np.array(history)


def inside_grid(mesh, grid):
    """Centros de la malla dentro de la superficie. Cerrada: paridad de rayos en z; si no, numero de giro."""
    if not mesh.is_watertight:
        return winding_number(mesh, grid.centers) > 0.5
    h, (nx, ny, nz) = grid.h, grid.nel
    tri = mesh.triangles
    off = np.array([0.5 + 1.234567e-4, 0.5 + 2.345678e-4]) * h  # corrimiento minimo: ningun rayo pasa por una arista
    lo, hi = tri[:, :, :2].min(1), tri[:, :, :2].max(1)
    i0 = np.clip(np.ceil((lo - off) / h), 0, None).astype(int)
    i1 = np.minimum(np.floor((hi - off) / h).astype(int), [nx - 1, ny - 1])
    n = np.clip(i1 - i0 + 1, 0, None)
    cnt = n[:, 0] * n[:, 1]
    tid = np.repeat(np.arange(len(tri)), cnt)                   # un par (triangulo, columna) por cada columna que cubre
    k = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    ii, jj = i0[tid, 0] + k // n[tid, 1], i0[tid, 1] + k % n[tid, 1]
    p = np.stack([ii, jj], 1) * h + off
    a, b, c = tri[tid, 0], tri[tid, 1], tri[tid, 2]
    cross = lambda u, v: u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    area = cross(b[:, :2] - a[:, :2], c[:, :2] - a[:, :2])
    ok = np.abs(area) > 1e-12                                   # triangulos verticales: el rayo no los corta
    lb = np.where(ok, cross(p - a[:, :2], c[:, :2] - a[:, :2]) / np.where(ok, area, 1), -1)
    lc = np.where(ok, cross(b[:, :2] - a[:, :2], p - a[:, :2]) / np.where(ok, area, 1), -1)
    hit = ok & (lb >= 0) & (lc >= 0) & (lb + lc <= 1)
    z = ((1 - lb - lc) * a[:, 2] + lb * b[:, 2] + lc * c[:, 2])[hit]
    col = (ii + nx * jj)[hit]
    span = max(nz * h, z.max() - z.min()) + 1 if len(z) else 1.0
    zmin = min(0.0, z.min()) if len(z) else 0.0
    key = np.sort(col + 0.999 * (z - zmin) / span)              # columna entera + altura normalizada en [0, 1)
    cz = (np.arange(nz) + 0.5) * h
    qcol = np.arange(nx * ny)
    below = np.searchsorted(key, qcol[:, None] + 0.999 * (cz[None] - zmin) / span) - np.searchsorted(key, qcol)[:, None]
    vol = (below % 2 == 1).reshape(ny, nx, nz).transpose(1, 0, 2)   # columna = i + nx*j
    return vol.ravel(order="F")


def winding_number(mesh, points, chunk=128):
    """Numero de giro generalizado (Jacobson et al. 2013): ~1 dentro y ~0 fuera, tolera mallas no cerradas."""
    tri = mesh.triangles
    w = np.zeros(len(points))
    lo, hi = mesh.bounds
    todo = np.flatnonzero(np.all((points >= lo) & (points <= hi), 1))   # fuera de la caja: 0
    for start in range(0, len(todo), chunk):
        idx = todo[start:start + chunk]
        a, b, c = (tri[None, :, k] - points[idx, None] for k in range(3))
        la, lb, lc = (np.linalg.norm(v, axis=-1) for v in (a, b, c))
        det = np.einsum("pfi,pfi->pf", a, np.cross(b, c))
        den = la * lb * lc + (a * b).sum(-1) * lc + (b * c).sum(-1) * la + (c * a).sum(-1) * lb
        w[idx] = np.arctan2(det, den).sum(1) / (2 * np.pi)   # angulo solido / 4 pi
    return np.abs(w)


def check_design(prob, mesh):
    """Analiza la pieza que se imprime: macizo el elemento cuyo centro queda dentro del STL."""
    solid = inside_grid(mesh, prob.grid).astype(float)
    report = analyze(prob, solid, float(mesh.volume))          # volumen exacto de la superficie, no de los voxeles
    report["piezas_sueltas"] = len(mesh.split(only_watertight=False)) - 1
    return solid, report


def analyze(prob, solid, vol_mm3):
    u, stiff = prob.solve(solid, 1.0)
    vm_all = prob.von_mises(u, stiff)
    vm = vm_all[solid > 0]
    margin = prob.cfg["seguridad"]["margen_apoyo_mm"]          # la esquina de un apoyo rigido es una singularidad
    near = np.zeros(len(solid), bool)
    for fix in prob.cfg["fijos"]:
        if "caja_mm" in fix:
            lo, hi = np.asarray(fix["caja_mm"], float)
            near |= np.all((prob.grid.centers >= lo - margin) & (prob.grid.centers <= hi + margin), -1)
        else:
            from scipy.ndimage import binary_dilation
            grow = int(np.ceil(margin / prob.grid.h))
            vol = prob.grid.as_volume(prob.region_elements(fix))
            near |= (binary_dilation(vol, iterations=grow) if grow else vol).ravel(order="F")
    vm_far = vm_all[(solid > 0) & ~near].max()
    mat = prob.cfg["material"]
    return dict(volumen_mm3=vol_mm3, masa_g=vol_mm3 * mat["densidad_g_cm3"] / 1000,
                       fraccion_solida=float(solid.mean()), flexibilidad_N_mm=float((prob.F * u).sum()),
                       desplazamiento_max_mm=float(np.linalg.norm(u.reshape(-1, 3, u.shape[1]), axis=1).max()),
                       von_mises_max_MPa=float(vm.max()), von_mises_p99_MPa=float(np.percentile(vm, 99)),
                       von_mises_max_lejos_apoyo_MPa=float(vm_far),
                       factor_seguridad=float(mat["resistencia_MPa"] / vm_far))


def export_surface(grid, phys, threshold, path):
    """Superficie cerrada por marching cubes sobre la densidad filtrada; da bordes redondeados."""
    import trimesh
    from skimage.measure import marching_cubes
    vol = np.pad(grid.as_volume(phys), 1)                      # borde vacio para cerrar la malla
    verts, faces, _, _ = marching_cubes(vol, threshold, spacing=(grid.h,) * 3)
    mesh = trimesh.Trimesh(verts - 0.5 * grid.h, faces)        # centro del voxel 0 en h/2
    if not mesh.is_watertight:                                 # puntos de silla de marching cubes: vertices repetidos
        mesh.merge_vertices()
        trimesh.repair.fill_holes(mesh)
    assert mesh.is_watertight, "la superficie no es cerrada"
    mesh.fix_normals()                                         # marching cubes puede dejar las normales hacia dentro
    assert mesh.volume > 0, "volumen no positivo: normales invertidas"
    mesh.export(path)
    return mesh


def plot(grid, phys, history, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    vol = grid.as_volume(phys)
    fig, ax = plt.subplots(1, 4, figsize=(16, 4))
    ext = lambda a, b: [0, grid.nel[a] * grid.h, 0, grid.nel[b] * grid.h]
    ax[0].imshow(vol.max(2).T, origin="lower", cmap="Greys", vmin=0, vmax=1, extent=ext(0, 1)); ax[0].set_title("vista superior (max en z)")
    ax[1].imshow(vol.max(1).T, origin="lower", cmap="Greys", vmin=0, vmax=1, extent=ext(0, 2)); ax[1].set_title("vista frontal (max en y)")
    ax[2].imshow(vol.max(0).T, origin="lower", cmap="Greys", vmin=0, vmax=1, extent=ext(1, 2)); ax[2].set_title("vista lateral (max en x)")
    for a in ax[:3]:
        a.set_xlabel("mm")
    ax[3].plot(history[:, 0], history[:, 1]); ax[3].set_xlabel("iteracion"); ax[3].set_ylabel("flexibilidad (N*mm)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("caso", type=Path, help="archivo JSON del caso")
    ap.add_argument("--salida", type=Path, help="carpeta de resultados (por defecto diseno/resultados/<nombre>)")
    args = ap.parse_args()
    cfg = json.loads(args.caso.read_text(encoding="utf-8"))
    out = args.salida or Path(__file__).parent / "resultados" / cfg["nombre"]
    out.mkdir(parents=True, exist_ok=True)
    seguro = cfg["seguridad"]
    assert 2 * cfg["radio_filtro_mm"] >= seguro["espesor_minimo_mm"], \
        "el filtro permite paredes mas finas que el espesor minimo de seguridad: suba radio_filtro_mm"
    t0 = time.time()
    lines = []
    log = lambda s: (print(s, flush=True), lines.append(s))
    prob = Problem(cfg)
    log(f"malla {tuple(int(n) for n in prob.grid.nel)} = {prob.grid.nel.prod()} elementos, {prob.grid.ndof} grados de libertad")
    if prob.islands:
        log(f"AVISO: {prob.islands} elementos del dominio no tocan ningun apoyo y se dejan fuera")
    phys, history = optimize(prob, log)
    mesh = export_surface(prob.grid, phys, cfg["umbral"], out / f"{cfg['nombre']}.stl")
    solid, report = check_design(prob, mesh)
    report["discrepancia_umbral"] = float(np.mean(solid != (phys > cfg["umbral"])))
    if "dominio_stl" in cfg:                                   # la pieza original con la misma malla y cargas
        import trimesh
        part = trimesh.load(Path(__file__).parent.parent / cfg["dominio_stl"]["archivo"])
        vol = part.volume if part.is_watertight else (~prob.void).sum() * prob.grid.h ** 3
        report["original"] = analyze(prob, (~prob.void).astype(float), float(vol))
        report["ahorro_masa"] = 1 - report["masa_g"] / report["original"]["masa_g"]
        mesh.copy().apply_translation(-np.asarray(cfg["dominio_stl"]["origen_mm"], float)).export(
            out / f"{cfg['nombre']}_montaje.stl")                # mismo marco que el STL original: sustituye al del robot
    report["factor_seguridad_requerido"] = seguro["factor_seguridad_minimo"]
    report["cumple_seguridad"] = report["factor_seguridad"] >= seguro["factor_seguridad_minimo"]
    report["segundos"] = round(time.time() - t0, 1)
    np.save(out / "densidad.npy", prob.grid.as_volume(phys))
    np.savetxt(out / "historial.csv", history, delimiter=",", header="iteracion,flexibilidad_N_mm,volumen,cambio", comments="")
    plot(prob.grid, phys, history, out / "vistas.png")
    (out / "caso.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "reporte.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    for k, v in report.items():
        log(f"{k}: {v:.4g}" if isinstance(v, float) else f"{k}: {v}")
    log("por caso: " + ", ".join(prob.case_names))
    if report["piezas_sueltas"]:
        log("AVISO: el STL tiene piezas sueltas; en un robot educativo pueden soltarse y tragarse")
    if not report["cumple_seguridad"]:
        log("AVISO: el diseno no alcanza el factor de seguridad pedido; suba fraccion_volumen")


if __name__ == "__main__":
    main()
