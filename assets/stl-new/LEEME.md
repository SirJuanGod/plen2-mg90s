# STL aligeradas con hexagonos y octogonos

Salida de `diseno/aligerar.py`. Las originales siguen en `assets/stl-mg90s/`, `assets/stl-oled/` y `assets/stl-mochila/`.
Se perforan solo las paredes planas; quedan intactos los ejes y cuernos de los servos, las guias y recorridos de
cables, los tornillos y demas agujeros pequenos, y los ejes de las articulaciones. Cada pieza se verifico con las
cargas de MuJoCo; las que no cumplen quedan iguales a la original. Detalle por pieza:
`diseno/resultados/aligerado/resumen.json`. Comparacion: `diseno/resultados/piezas_original_vs_aligerada.png`.
