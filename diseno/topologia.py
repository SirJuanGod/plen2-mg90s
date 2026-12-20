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

DIRECT_MAX_DOF = 20000                                         # por encima, gradiente conjugado con multimalla
CG_TOL = 1e-8                                                  # residuo relativo del gradiente conjugado
E_MIN_RATIO = 1e-9                                             # rigidez del vacio, evita una matriz singular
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

    def nodes_in(self, box):
        lo, hi = np.asarray(box, float)
        inside = np.all((self.node_xyz >= lo - 1e-9) & (self.node_xyz <= hi + 1e-9), -1)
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
        self.F = np.zeros(g.ndof)
        for load in cfg["cargas"]:
            nodes = g.nodes_in(load["caja_mm"])
            w = g.load_weights(nodes)
            for axis, f in enumerate(load["fuerza_N"]):
                self.F[3 * nodes + axis] += f * w
        fixed = []
        for fix in cfg["fijos"]:
            nodes = g.nodes_in(fix["caja_mm"])
            fixed += [3 * nodes + "xyz".index(a) for a in fix["ejes"]]
        self.fixed = np.unique(np.concatenate(fixed))
        self.free = np.setdiff1d(np.arange(g.ndof), self.fixed)
        n = g.nel.prod()
        self.solid = np.zeros(n, bool)
        self.void = np.zeros(n, bool)
        for box in cfg["solido"]:
            self.solid |= g.elements_in(box)
        for box in cfg["vacio"]:
            self.void |= g.elements_in(box)
        assert not (self.solid & self.void).any(), "una zona es solida y vacia a la vez"
        xyz = np.repeat(g.node_xyz - g.node_xyz.mean(0), 3, 0)   # modos de cuerpo rigido para la multimalla
        axis = np.tile(np.arange(3), len(g.node_xyz))
        modes = np.zeros((g.ndof, 6))
        modes[np.arange(g.ndof), axis] = 1
        for m, (a, b) in enumerate(((0, 1), (1, 2), (0, 2))):    # giro en el plano (a, b)
            modes[axis == a, 3 + m] = -xyz[axis == a, b]
            modes[axis == b, 3 + m] = xyz[axis == b, a]
        self.rigid_modes, self.last = modes[self.free], None
        e = g.edof
        self.iK, self.jK = np.kron(e, np.ones((24, 1), int)).ravel(), np.kron(e, np.ones((1, 24), int)).ravel()

    def solve(self, x, p):
        """Desplazamientos (mm) para densidades x con modulo E_min + x^p (E - E_min)."""
        stiff = self.E * (E_MIN_RATIO + x ** p * (1 - E_MIN_RATIO))
        K = sp.csr_matrix(((self.KE.ravel()[None] * (stiff / self.E)[:, None]).ravel(), (self.iK, self.jK)),
                          shape=(self.grid.ndof,) * 2)[self.free][:, self.free]
        f = self.F[self.free]
        if len(f) < DIRECT_MAX_DOF:
            sol = spsolve(K.tocsc(), f)
        else:                                                  # gradiente conjugado con multimalla algebraica
            ml = pyamg.smoothed_aggregation_solver(K, B=self.rigid_modes, symmetry="symmetric")
            residuals = []
            sol = ml.solve(f, x0=self.last, tol=CG_TOL, accel="cg", maxiter=2000, residuals=residuals)
            assert residuals[-1] <= CG_TOL * np.linalg.norm(f) * 1.01, f"el solver no convergio: {residuals[-1]:.2e}"
            self.last = sol
        u = np.zeros(self.grid.ndof)
        u[self.free] = sol
        assert np.all(np.isfinite(u)), "la solucion tiene valores no finitos: revise apoyos y cargas"
        return u, stiff

    def von_mises(self, u, stiff):
        """Tension de von Mises en el centro de cada elemento, en MPa."""
        sigma = (u[self.grid.edof] @ strain_matrix(np.zeros(3), self.grid.h).T @ self.D.T) * (stiff / self.E)[:, None]
        sx, sy, sz, tyz, txz, txy = sigma.T
        return np.sqrt(0.5 * ((sx - sy) ** 2 + (sy - sz) ** 2 + (sz - sx) ** 2) + 3 * (tyz ** 2 + txz ** 2 + txy ** 2))


def optimize(prob, log):
    cfg, g = prob.cfg, prob.grid
    vf, p, move = cfg["fraccion_volumen"], cfg["penalizacion"], cfg["paso_maximo"]
    H, Hs = density_filter(g, cfg["radio_filtro_mm"])
    n = g.nel.prod()
    x = np.full(n, vf)
    x[prob.solid], x[prob.void] = 1, 0
    phys = x.copy()
    history = []
    for it in range(cfg["iteraciones_max"]):
        u, _ = prob.solve(phys, p)
        ue = u[g.edof]
        ce = np.einsum("ij,jk,ik->i", ue, prob.KE, ue)        # energia de deformacion con material solido
        compliance = float(((E_MIN_RATIO + phys ** p * (1 - E_MIN_RATIO)) * ce).sum())
        dc = -p * phys ** (p - 1) * (1 - E_MIN_RATIO) * ce
        dc = H @ (dc / Hs)                                     # regla de la cadena del filtro de densidad
        dv = H @ (np.ones(n) / Hs)
        lo, hi = 0.0, 1e9
        while (hi - lo) / (hi + lo) > 1e-4:                    # biseccion del multiplicador de volumen
            lmid = (lo + hi) / 2
            new = np.clip(x * np.sqrt(np.maximum(-dc, 0) / dv / lmid), x - move, x + move).clip(0, 1)
            new[prob.solid], new[prob.void] = 1, 0
            new_phys = (H @ new) / Hs
            new_phys[prob.solid], new_phys[prob.void] = 1, 0
            lo, hi = (lmid, hi) if new_phys.mean() > vf else (lo, lmid)
        change = float(np.abs(new - x).max())
        x, phys = new, new_phys
        history.append((it, compliance, float(phys.mean()), change))
        log(f"it {it:3d}  flexibilidad {compliance:10.4f} N*mm  volumen {phys.mean():.3f}  cambio {change:.3f}")
        if change < cfg["tolerancia"]:
            break
    return phys, np.array(history)


def check_design(prob, mesh):
    """Analiza la pieza que se imprime: macizo el elemento cuyo centro queda dentro del STL."""
    solid = mesh.contains(prob.grid.centers).astype(float)
    u, stiff = prob.solve(solid, 1.0)
    vm = prob.von_mises(u, stiff)[solid > 0]
    mat = prob.cfg["material"]
    vol_mm3 = float(mesh.volume)                               # volumen exacto de la superficie, no de los voxeles
    return solid, dict(volumen_mm3=vol_mm3, masa_g=vol_mm3 * mat["densidad_g_cm3"] / 1000,
                       fraccion_solida=float(solid.mean()), flexibilidad_N_mm=float(prob.F @ u),
                       desplazamiento_max_mm=float(np.abs(u.reshape(-1, 3)).max()),
                       von_mises_max_MPa=float(vm.max()), von_mises_p99_MPa=float(np.percentile(vm, 99)),
                       factor_seguridad=float(mat["resistencia_MPa"] / vm.max()),
                       piezas_sueltas=len(mesh.split(only_watertight=False)) - 1)


def export_surface(grid, phys, threshold, path):
    """Superficie cerrada por marching cubes sobre la densidad filtrada; da bordes redondeados."""
    import trimesh
    from skimage.measure import marching_cubes
    vol = np.pad(grid.as_volume(phys), 1)                      # borde vacio para cerrar la malla
    verts, faces, _, _ = marching_cubes(vol, threshold, spacing=(grid.h,) * 3)
    mesh = trimesh.Trimesh(verts - 0.5 * grid.h, faces)        # centro del voxel 0 en h/2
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
    log(f"malla {tuple(prob.grid.nel)} = {prob.grid.nel.prod()} elementos, {prob.grid.ndof} grados de libertad")
    phys, history = optimize(prob, log)
    mesh = export_surface(prob.grid, phys, cfg["umbral"], out / f"{cfg['nombre']}.stl")
    solid, report = check_design(prob, mesh)
    report["discrepancia_umbral"] = float(np.mean(solid != (phys > cfg["umbral"])))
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
    if report["piezas_sueltas"]:
        log("AVISO: el STL tiene piezas sueltas; en un robot educativo pueden soltarse y tragarse")
    if not report["cumple_seguridad"]:
        log("AVISO: el diseno no alcanza el factor de seguridad pedido; suba fraccion_volumen")


if __name__ == "__main__":
    main()
