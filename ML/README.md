# ML: entrenamiento y evaluación

[← README principal](../README.md)

```bash
python ML/train.py --hours 1                 # guarda la mejor red en src/pi/policy.npz
python ML/train.py --hours 1 --resume        # sigue desde ML/runs/<name>/last.pt
torchrun --standalone --nproc_per_node=2 ML/train.py --hours 1   # dos GPU, --envs robots en cada una
python ML/evaluate.py                        # postura fija, PD optimizado y red, con los mismos robots
python ML/evaluate.py --tune                 # vuelve a ajustar el PD (parte de pd.npy)
python ML/evaluate.py --check                # con GPU: ¿cae igual en MuJoCo Warp que en MuJoCo?
torchrun --standalone --nproc_per_node=2 ML/bench.py --envs 8192   # velocidad, para elegir robots por GPU
python ML/test_regresion.py --guardar        # antes de tocar el código
python ML/test_regresion.py                  # después: falla si cambia un solo número
```

## env.py: miles de robots con defectos

La red solo ve lo que verá en el robot real (`src/pi/policy.py`): IMU, sus acciones anteriores y la coreografía.

- **Simulación:** física a `STEP = 0.004` s y red a 50 Hz. Al final de cada coreografía el robot se queda quieto `HOLD = 0.6` s.
- **Choques:** solo los pies chocan con el suelo y entre sí, que es lo que hace falta para equilibrarse.
- **Coreografías fuera del entrenamiento:**
  - `EXCLUDED`: levantarse del suelo es otra tarea, y en las demás los brazos golpean la mochila y las piernas no lo arreglan.
  - `HELD_OUT`: no se usan nunca al entrenar; sirven para medir si la red generaliza a movimientos que no ha visto.
- **Referencia (`_reference`):** es cinemática. Para cada fotograma calcula la orientación del torso, su altura y el reparto de peso entre pies, suponiendo la suela de apoyo plana. No interviene la dinámica, así que nunca contiene una caída. El 64 % de los fotogramas repite el anterior y se copia.
- **GPU (`WarpBatch`):** hace con MuJoCo Warp (float32) lo mismo que `mujoco.batch`. `Env` sigue en NumPy, compartiendo `policy.py` con la Raspberry: antes de cada paso sube `qpos`, `qvel` y `ctrl`, y después baja lo que lee. Cada paso se captura como grafo CUDA. El aviso de 8 iteraciones del solver es esperado. Con `warp=True` y sin GPU, Warp corre en el procesador (para pruebas).

### Realismo (`RANDOM`): cada robot sortea sus defectos al reiniciarse

Los rangos de velocidad, holgura y retardo vienen de una fuente que no pudimos verificar («PLEN-ISAAC»: 4.45–9.13 rad/s, holgura 0.026–0.069 rad, retardo 40–96 ms). El límite bajo de velocidad baja a 3 rad/s porque con carga los servos van más lentos. El resto son márgenes prudentes.

| Parámetro | Significado |
|---|---|
| `speed`, `torque`, `lash`, `delay`, `stiffness` | velocidad, escala de par, holgura, retardo y rigidez de cada servo |
| `zero` | error al montar cada horn (±2°) |
| `mass`, `com`, `links` | escala de masa, desplazamiento del centro de masas y error de masa de cada pieza y servo |
| `friction`, `floor` | fricción del pie y constante de tiempo del contacto pie-suelo (baldosa … alfombra) |
| `mount`, `gyro_*`, `accel_*` | error de montaje del IMU, sesgo y ruido |
| `push` | un empujón cada 3 s de media |
| `armature` | inercia del motor vista a través de la reductora, por servo (× 1e-4 kg·m²) |
| `supply`, `current`, `load` | fuente de los servos (portapilas 2 × 18650 y regulador de la shield, sin medir): ohmios, límite de A y A de la Pi si comparte fuente |
| `pwm` | el PCA9685 a 50 Hz solo da pasos de 4.9 µs (~0.47°); cada servo cae en su propia rejilla |

- **Tensión:** `VOLT = 5.0` V sin carga. Un MG90S bloqueado consume `STALL = 0.75` A (la hoja de datos dice 0.7–0.9 A). Con mucha corriente cae el voltaje y el regulador la limita, así que todos los servos pierden par a la vez. Los condensadores hacen que no caiga de golpe.
- **Retardo y holgura:** cada servo obedece la orden que le llegó hace `delay` pasos y no nota errores menores que su holgura.
- **Topes:** los comandos se recortan a los topes de `policy.STOPS`, porque la Raspberry nunca manda un giro en el que chocan piezas.
- **Robot ideal:** `IDEAL` es el mismo robot sin defectos y con el servo de catálogo; sirve para medir cuánto cuesta el realismo.

### Recompensa

Las definiciones y los pesos (`WEIGHTS`) están en la Tabla III del artículo. `balance` mide el centro de masas respecto a la suela, o al segmento entre las dos suelas, usando el 60 % del tamaño de la suela.

## train.py

- **PPO de `rsl_rl`.** Con `torchrun` hay un proceso por GPU, cada GPU simula robots distintos y `rsl_rl` promedia los gradientes.
- **Reparto de coreografías:** la primera GPU practica todas por igual; la segunda insiste en las que peor salen (`odds`: más robots cuanto más lejos de las mejores, con un máximo del 10 % por coreografía). Con una sola GPU, la mitad de los robots hace cada cosa.
- **Calidad `Qc`:** 0 = siempre se cae; 1 = entera y con la postura exacta. Se suma entre las GPU en cada iteración.
- **Espejo:** cada muestra se usa también vista en un espejo. En PLEN2 el lado contrario lleva el signo cambiado, y las magnitudes sin signo (velocidad, par…) no cambian.
- **Validación cada 100 iteraciones:** elige la mejor red por la tarea (terminar de pie), no por la recompensa. Si la corrida es más corta que una validación, se guarda la última.
- **Exportación:** la red se exporta en el formato de `policy.py`, con la misma normalización recortada a ±5 que usa la Raspberry.

## evaluate.py

- **PD de comparación:** cadera y tobillo reaccionan a la inclinación y a su velocidad, con 8 ganancias (`pd.npy`). `PD_UNITS` son los grados por unidad con los que se optimizó `pd.npy`.
- **`tune`:** búsqueda por entropía cruzada (12 rondas × 16 candidatos × 3 robots por coreografía).
- **`mcnemar`:** prueba exacta con los pares discordantes. Es solo descriptiva: los robots de una misma coreografía no son independientes (ver `paper/analisis/resultados.py`).
- **`--check`:** usa los mismos robots en los dos simuladores. Las trayectorias divergen, pero las tasas de caída no deberían.

## kaggle/

```bash
python ML/kaggle/launch.py --hours 3     # sube el proyecto como dataset privado y entrena en dos T4
python ML/kaggle/launch.py --bench       # solo mide la velocidad con 1 y 2 GPU y distintos números de robots
kaggle kernels logs -f <usuario>/plen2-gpu
kaggle kernels output <usuario>/plen2-gpu -p ML/kaggle_out/<nombre>
```

- Kaggle da 30 h de GPU por semana. Hace falta la CLI `kaggle` con sesión iniciada.
- El dataset se sube como `PLEN2.bin`, porque si Kaggle lo reconoce como zip lo descomprime y lo rechaza sin avisar. Kaggle tarda unos minutos en procesarlo.
- `run.py` corre en Kaggle: instala MuJoCo Warp y `rsl_rl`, entrena, evalúa y deja solo los resultados como salida. `launch.py` le escribe las horas y la huella del dataset.
- `run_uniforme.py` es el experimento de control del currículo: igual, pero las dos GPU reparten las coreografías por igual.
- Si una prueba de `bench` falla, suele ser por falta de memoria de la GPU.

## kaggle_out/

Resultados de cada corrida: redes (`best.npz`), registros (`log.csv`, `calidad.csv`) y evaluaciones. `corrida_2gpu` es la del artículo; `corrida_uniforme`, el experimento de control.
