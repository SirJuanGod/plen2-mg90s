# :triangular_ruler: Diseño: optimización topológica

[:arrow_left: Volver al README principal](../README.md)

Optimización topológica 3D por densidad (SIMP), con filtro de densidad y criterio de optimalidad, siguiendo a Andreassen et al. (2011) y Liu y Tovar (2014). Usa elementos hexaédricos de 8 nodos y trabaja en mm, N y MPa.

```bash
pip install numpy scipy pyamg trimesh rtree scikit-image matplotlib
python diseno/topologia.py diseno/casos/mensula.json   # resultados en diseno/resultados/mensula
python diseno/test_topologia.py                        # pruebas contra soluciones analíticas
```

## :page_facing_up: Caso (`casos/*.json`)

| Campo | Significado |
|---|---|
| `tamano_mm`, `voxel_mm` | Caja de diseño y tamaño del elemento |
| `material` | `E_MPa`, `nu`, `resistencia_MPa`, `densidad_g_cm3` |
| `fijos` | Cajas de nodos empotrados y ejes fijados (`"xyz"`) |
| `cargas` | Cajas de nodos y fuerza total en N, repartida con la regla del trapecio |
| `solido`, `vacio` | Zonas que siempre llevan material (apoyos, tornillos) o nunca (huecos de servos, cables) |
| `fraccion_volumen` | Fracción de la caja que puede ocupar el material |
| `radio_filtro_mm` | Tamaño mínimo de pieza, en torno a 2 veces el radio |
| `umbral` | Densidad a partir de la cual el elemento se imprime |
| `seguridad` | `espesor_minimo_mm` y `factor_seguridad_minimo` para uso educativo |

Todos los campos son obligatorios; no hay valores por defecto.

## :bar_chart: Resultados

- **`<nombre>.stl`:** superficie cerrada obtenida con marching cubes sobre la densidad filtrada, con bordes redondeados.
- **`reporte.json`:** volumen, masa, flexibilidad, desplazamiento máximo, tensión de von Mises y factor de seguridad de la pieza del STL (macizo cada elemento cuyo centro queda dentro de la superficie), piezas sueltas y discrepancia con el umbral de densidad.
- **`vistas.png`:** proyecciones de la densidad y curva de convergencia.
- **`densidad.npy`, `historial.csv`, `caso.json`:** datos para repetir el análisis.

## :white_check_mark: Validación

- **Tracción:** coincide con `F L / (E A)` y con `σ = F/A`.
- **Voladizo:** la flecha converge a Euler-Bernoulli al refinar la malla (14 %, 4.4 % y 1.3 % con voxel de 2, 1 y 0.5 mm).
- **Simetría:** un caso simétrico da un diseño simétrico y respeta el volumen.
- **Solver:** el gradiente conjugado con multimalla coincide con el solver directo.

> [!WARNING]
> Los hexaedros lineales son algo más rígidos que la pieza real: con voxel de 1 mm, alrededor de un 4 % en flexión. La tensión se evalúa en el centro de cada elemento, así que subestima los picos en esquinas. El factor de seguridad mínimo debe cubrir ambas cosas, y la pieza impresa debe probarse.
