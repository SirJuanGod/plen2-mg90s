# :triangular_ruler: Diseño: optimización topológica

[:arrow_left: Volver al README principal](../README.md)

Optimización topológica 3D por densidad (SIMP), con filtro de densidad y criterio de optimalidad, siguiendo a Andreassen et al. (2011) y Liu y Tovar (2014). Usa elementos hexaédricos de 8 nodos y trabaja en mm, N y MPa.

```bash
pip install numpy scipy pyamg trimesh rtree scikit-image matplotlib
python diseno/topologia.py diseno/casos/mensula.json   # resultados en diseno/resultados/mensula
python diseno/test_topologia.py                        # pruebas contra soluciones analíticas
python diseno/cargas_mujoco.py left_thigh_roll left_thigh_yaw --robots 4 --salida diseno/resultados/cargas_cadera_izq.json
python diseno/topologia.py diseno/casos/cadera_izq.json  # soporte real de la cadera
```

## :robot: Piezas del robot

Para optimizar una STL del robot, el caso la declara en `dominio_stl`. Solo se diseña dentro de la pieza, así que la versión optimizada encaja en los mismos servos y tornillos. Las cargas salen de `cargas_mujoco.py`, que mide en cada paso de control la fuerza y el par que el soporte transmite al cuerpo siguiente, en el marco del soporte. Lo hace en las coreografías de entrenamiento, con la red adoptada y robots aleatorizados, y toma solo los pasos en que el robot sigue de pie.

Las cargas se toman cada 20 ms, el paso de control, así que un impacto más breve puede no quedar registrado. Las caídas no están incluidas.

## :page_facing_up: Caso (`casos/*.json`)

| Campo | Significado |
|---|---|
| `tamano_mm`, `voxel_mm` | Caja de diseño y tamaño del elemento |
| `material` | `E_MPa`, `nu`, `resistencia_MPa`, `densidad_g_cm3` |
| `fijos` | Cajas de nodos empotrados y ejes fijados (`"xyz"`) |
| `cargas` | Cajas de nodos y fuerza total en N, repartida con la regla del trapecio, o `par_Nm`: un par puro repartido como fuerzas tangenciales |
| `casos_carga` | En lugar de `cargas`: lista de casos `{nombre, cargas}`; se minimiza la suma de las flexibilidades y se informa la peor tensión |
| `dominio_stl` | Opcional: `archivo` (ruta desde la raíz del repositorio) y `origen_mm`. Lo que queda fuera de la STL es vacío y no entra en el sistema; las cargas y los apoyos solo actúan sobre nodos con material |
| `solido`, `vacio` | Zonas que siempre llevan material (apoyos, tornillos) o nunca (huecos de servos, cables) |
| `fraccion_volumen` | Fracción del dominio (la caja o la STL) que puede ocupar el material |
| `radio_filtro_mm` | Tamaño mínimo de pieza, en torno a 2 veces el radio |
| `umbral` | Densidad a partir de la cual el elemento se imprime |
| `seguridad` | `espesor_minimo_mm`, `factor_seguridad_minimo` y `margen_apoyo_mm`: franja alrededor de los apoyos que no cuenta para el factor de seguridad |

Salvo `dominio_stl` y la elección entre `cargas` y `casos_carga`, todos los campos son obligatorios; no hay valores por defecto.

## :bar_chart: Resultados

- **`<nombre>.stl`:** superficie cerrada obtenida con marching cubes sobre la densidad filtrada, con bordes redondeados.
- **`reporte.json`:** volumen, masa, flexibilidad, desplazamiento máximo, tensión de von Mises y factor de seguridad de la pieza del STL (macizo cada elemento cuyo centro queda dentro de la superficie), piezas sueltas y discrepancia con el umbral de densidad. Con `dominio_stl` incluye además la pieza original analizada igual, en `original`, y el `ahorro_masa`.
- **`<nombre>_montaje.stl`:** con `dominio_stl`, la pieza en el marco de la STL original, lista para reemplazarla.
- **`vistas.png`:** proyecciones de la densidad y curva de convergencia.
- **`densidad.npy`, `historial.csv`, `caso.json`:** datos para repetir el análisis.

## :white_check_mark: Validación

- **Tracción:** coincide con `F L / (E A)` y con `σ = F/A`.
- **Voladizo:** la flecha converge a Euler-Bernoulli al refinar la malla (14 %, 4.4 % y 1.3 % con voxel de 2, 1 y 0.5 mm).
- **Simetría:** un caso simétrico da un diseño simétrico y respeta el volumen.
- **Solver:** el gradiente conjugado con multimalla coincide con el solver directo.
- **Dominio STL y par:** una barra limitada por una STL dentro de una caja mayor da la tracción exacta; un par en su extremo da el giro de Saint-Venant para barra cuadrada (−1.7 %).

> [!WARNING]
> Los hexaedros lineales son algo más rígidos que la pieza real: con voxel de 1 mm, alrededor de un 4 % en flexión. La tensión se evalúa en el centro de cada elemento, así que subestima los picos en esquinas. Un apoyo rígido con esquina viva produce una tensión que crece sin límite al refinar la malla, por eso el factor de seguridad se calcula fuera de `margen_apoyo_mm`; `von_mises_max_MPa` conserva el pico. El factor de seguridad mínimo debe cubrir todo esto, y la pieza impresa debe probarse.
