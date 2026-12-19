# paper: artículo y scripts que generan sus números

[← README principal](../README.md)

```bash
python paper/analisis/resultados.py          # evalúa en CPU (unos 12 min) y escribe results.tex y por_rutina.csv
python paper/analisis/resultados.py --cache  # reutiliza la evaluación guardada (evaluacion_cpu.npz)
python paper/figs.py                         # figuras, desde ML/kaggle_out/corrida_2gpu
cd paper && latexmk -pdf main.tex            # versión anónima para la revisión
cd paper && pdflatex -jobname=main_final "\def\FINAL{}\input{main}"   # versión con autores y agradecimientos
MUJOCO_GL=egl python paper/analisis/video_pd_rl.py 12 18 28 2A 2D     # assets/video/pd_vs_rl.mp4
```

`results.tex` lo genera `resultados.py`; no lo edites a mano.

## analisis/

| Script | Qué responde |
|---|---|
| `resultados.py` | Todos los números de la evaluación final (Tablas VI y X, resumen). |
| `ablacion.py` | Currículo contra reparto uniforme, con los mismos 56 × 32 robots. |
| `pd_rutina.py` | ¿Salva un PD ajustado a cada rutina difícil? (el mismo método que `tune()`, en una sola rutina) |
| `offset.py` | ¿Hay un ajuste fijo de las 12 articulaciones de las piernas, dentro del margen de la red, que salve la rutina? |
| `video_pd_rl.py` | Video lado a lado del mismo robot con el PD y con la red. |

**Estadística (`resultados.py`).** Cada controlador se prueba con los mismos 32 robots aleatorios por coreografía, más un robot ideal. McNemar sobre los pares (rutina, robot) es solo descriptivo. La inferencia toma la coreografía como unidad, con Wilcoxon pareado y un intervalo bootstrap del 95 % de la diferencia media, porque los robots de una misma rutina no son independientes.

**Video (`video_pd_rl.py`).** Usa los robots de la evaluación (semilla 123) y elige, en cada coreografía, el primero que se cae con el PD y termina de pie con la red. El video va a 25 fps, porque toma un paso de cada dos a 50 Hz, y queda quieto 1 s al final.

**Figuras (`figs.py`).** Son de una columna IEEE. Las curvas se suavizan con una media móvil exponencial, como TensorBoard.
