"""Pruebas contra soluciones analiticas y simetrias: python diseno/test_topologia.py"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import topologia as tp  # noqa: E402

PLA = {"E_MPa": 2300.0, "nu": 0.35, "resistencia_MPa": 30.0, "densidad_g_cm3": 1.24}


def case(size, h, fijos, cargas, **extra):
    return dict(nombre="prueba", tamano_mm=size, voxel_mm=h, material=PLA, fijos=fijos, cargas=cargas,
                solido=[], vacio=[], **extra)


def tension():
    """Barra a traccion con apoyos deslizantes: delta = F L / (E A), exacta con hexaedros lineales."""
    L, b, F = 30.0, 6.0, 120.0
    prob = tp.Problem(case([L, b, b], 1.0,
                           [{"caja_mm": [[0, 0, 0], [0, b, b]], "ejes": "x"},
                            {"caja_mm": [[0, 0, 0], [L, 0, b]], "ejes": "y"},
                            {"caja_mm": [[0, 0, 0], [L, b, 0]], "ejes": "z"}],
                           [{"caja_mm": [[L, 0, 0], [L, b, b]], "fuerza_N": [F, 0, 0]}]))
    u, stiff = prob.solve(np.ones(prob.grid.nel.prod()), 1.0)
    tip = u[3 * prob.grid.nodes_in([[L, 0, 0], [L, b, b]])]
    expected = F * L / (PLA["E_MPa"] * b * b)
    assert np.allclose(tip, expected, rtol=1e-6), (tip.mean(), expected)
    vm = prob.von_mises(u, stiff)
    assert np.allclose(vm, F / b ** 2, rtol=1e-6), (vm.min(), vm.max())   # traccion pura: sigma = F/A
    print(f"traccion: {tip.mean():.6f} mm, analitico {expected:.6f} mm; von Mises {vm.mean():.4f} MPa = F/A")


def bending():
    """Voladizo: la flecha se acerca a Euler-Bernoulli F L^3 / (3 E I) al refinar (hexaedros lineales son rigidos)."""
    L, b, F = 40.0, 4.0, 2.0
    errors = []
    for h in (2.0, 1.0, 0.5):
        prob = tp.Problem(case([L, b, b], h, [{"caja_mm": [[0, 0, 0], [0, b, b]], "ejes": "xyz"}],
                               [{"caja_mm": [[L, 0, 0], [L, b, b]], "fuerza_N": [0, 0, -F]}]))
        u, _ = prob.solve(np.ones(prob.grid.nel.prod()), 1.0)
        tip = -u[3 * prob.grid.nodes_in([[L, 0, 0], [L, b, b]]) + 2].mean()
        expected = F * L ** 3 / (3 * PLA["E_MPa"] * b ** 4 / 12)
        errors.append(abs(tip - expected) / expected)
        print(f"voladizo h={h} mm: flecha {tip:.4f} mm, Euler-Bernoulli {expected:.4f} mm, error {errors[-1]:.1%}")
    assert errors[0] > errors[1] > errors[2] and errors[2] < 0.10, errors


def symmetry_and_volume():
    """Carga centrada en un puente simetrico: el diseno debe ser simetrico y cumplir el volumen."""
    cfg = case([24, 8, 6], 1.0,
               [{"caja_mm": [[0, 0, 0], [0, 8, 0]], "ejes": "xyz"}, {"caja_mm": [[24, 0, 0], [24, 8, 0]], "ejes": "xyz"}],
               [{"caja_mm": [[11, 0, 6], [13, 8, 6]], "fuerza_N": [0, 0, -10]}],
               fraccion_volumen=0.3, penalizacion=3.0, radio_filtro_mm=1.5, paso_maximo=0.2,
               iteraciones_max=30, tolerancia=0.01)
    prob = tp.Problem(cfg)
    phys, hist = tp.optimize(prob, lambda s: None)
    vol = prob.grid.as_volume(phys)
    assert abs(phys.mean() - 0.3) < 2e-3, phys.mean()
    assert np.allclose(vol, vol[::-1], atol=1e-3), np.abs(vol - vol[::-1]).max()   # espejo en x
    assert np.allclose(vol, vol[:, ::-1], atol=1e-3), np.abs(vol - vol[:, ::-1]).max()   # espejo en y
    assert hist[-1, 1] < hist[0, 1], "la flexibilidad no bajo"
    print(f"simetria y volumen: volumen {phys.mean():.4f}, flexibilidad {hist[0, 1]:.3f} -> {hist[-1, 1]:.3f} N*mm")


def amg_matches_direct():
    """El gradiente conjugado con multimalla da lo mismo que el solver directo, tambien con densidades mixtas."""
    prob = tp.Problem(case([20, 6, 6], 1.0, [{"caja_mm": [[0, 0, 0], [0, 6, 6]], "ejes": "xyz"}],
                           [{"caja_mm": [[20, 0, 0], [20, 6, 6]], "fuerza_N": [0, 3, -2]}]))
    x = np.random.default_rng(0).uniform(0.05, 1, prob.grid.nel.prod())
    direct, _ = prob.solve(x, 3.0)
    tp.DIRECT_MAX_DOF, saved = 0, tp.DIRECT_MAX_DOF
    try:
        amg, _ = prob.solve(x, 3.0)
    finally:
        tp.DIRECT_MAX_DOF = saved
    err = np.linalg.norm(amg - direct) / np.linalg.norm(direct)
    assert err < 1e-6, err
    print(f"multimalla frente a directo: error relativo {err:.1e}")


def stl_check():
    """Una caja que cubre la barra a traccion da la solucion analitica; dos cajas separadas son una pieza suelta."""
    import trimesh
    L, b, F = 30.0, 6.0, 120.0
    prob = tp.Problem(case([L, b, b], 1.0,
                           [{"caja_mm": [[0, 0, 0], [0, b, b]], "ejes": "x"},
                            {"caja_mm": [[0, 0, 0], [L, 0, b]], "ejes": "y"},
                            {"caja_mm": [[0, 0, 0], [L, b, 0]], "ejes": "z"}],
                           [{"caja_mm": [[L, 0, 0], [L, b, b]], "fuerza_N": [F, 0, 0]}]))
    bar = trimesh.creation.box(bounds=[[0, 0, 0], [L, b, b]])
    solid, rep = tp.check_design(prob, bar)
    assert solid.all() and rep["piezas_sueltas"] == 0
    assert np.isclose(rep["von_mises_max_MPa"], F / b ** 2, rtol=1e-6) and np.isclose(rep["volumen_mm3"], L * b * b)
    loose = trimesh.util.concatenate([bar, trimesh.creation.box(bounds=[[0, 0, 10], [2, 2, 12]])])
    assert tp.check_design(prob, loose)[1]["piezas_sueltas"] == 1
    print(f"STL: von Mises {rep['von_mises_max_MPa']:.4f} MPa = F/A, volumen {rep['volumen_mm3']:.1f} mm3, pieza suelta detectada")


def filter_is_symmetric():
    H, Hs = tp.density_filter(tp.Grid([6, 5, 4], 1.0), 2.5)
    assert abs(H - H.T).max() == 0 and np.all(Hs > 0)
    print("filtro simetrico")


if __name__ == "__main__":
    tension()
    bending()
    filter_is_symmetric()
    amg_matches_direct()
    stl_check()
    symmetry_and_volume()
    print("todo correcto")
