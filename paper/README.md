# paper: artículo y scripts que generan sus números

[← README principal](../README.md)

```bash
python paper/analisis/resultados.py          # evalúa en CPU (unos 12 min) y escribe results.tex y por_rutina.csv
python paper/analisis/resultados.py --cache  # reutiliza la evaluación guardada (evaluacion_cpu.npz)
cd paper && latexmk -pdf main.tex            # versión anónima para la revisión
cd paper && pdflatex -jobname=main_final "\def\FINAL{}\input{main}"   # versión con autores y agradecimientos
```

`results.tex` lo genera `resultados.py`; no lo edites a mano.

## analisis/

| Script | Qué responde |
|---|---|
| `resultados.py` | Todos los números de la evaluación final (Tablas VI y X, resumen). |
| `ablacion.py` | Currículo contra reparto uniforme, con los mismos 56 × 32 robots. |
| `pd_rutina.py` | ¿Salva un PD ajustado a cada rutina difícil? (el mismo método que `tune()`, en una sola rutina) |
| `offset.py` | ¿Hay un ajuste fijo de las 12 articulaciones de las piernas, dentro del margen de la red, que salve la rutina? |

**Estadística (`resultados.py`).** Cada controlador se prueba con los mismos 32 robots aleatorios por coreografía, más un robot ideal. McNemar sobre los pares (rutina, robot) es solo descriptivo. La inferencia toma la coreografía como unidad, con Wilcoxon pareado y un intervalo bootstrap del 95 % de la diferencia media, porque los robots de una misma rutina no son independientes.

Las figuras (`fig_*.pdf`) y el video (`assets/video/pd_vs_rl.mp4`) quedan como archivos; los scripts que los generaron están en el historial de git.
