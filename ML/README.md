# :brain: ML: entrenamiento y evaluación

[:arrow_left: Volver al README principal](../README.md)

```bash
python ML/train.py --hours 1                 # guarda la mejor red en src/pi/policy.npz
python ML/train.py --hours 1 --resume        # continúa desde ML/runs/<name>/last.pt
python ML/train.py --iters 500 --resume      # continúa durante 500 iteraciones
python ML/train.py --tilt angles --finetune ML/kaggle_out/corrida_angles/last.pt   # parte del actor de otra corrida
python ML/train.py --hours 3 --patience 0    # sin parada temprana (por defecto para tras 10 validaciones sin mejora)
python ML/train.py --hours 1 --tilt angles   # inclinación en ángulos, en ejes del MPU6050
python ML/train.py --hours 1 --tilt imu      # ángulos, giroscopio y acelerómetro del MPU6050
torchrun --standalone --nproc_per_node=2 ML/train.py --hours 1
python ML/evaluate.py                        # postura fija, controlador PD y red con los mismos robots
python ML/evaluate.py --tune                 # reajusta las ganancias del PD
python ML/evaluate.py --check                # compara MuJoCo y MuJoCo Warp
torchrun --standalone --nproc_per_node=2 ML/bench.py --envs 8192
python ML/test_regresion.py --guardar        # registra las salidas de referencia
python ML/test_regresion.py                  # verifica que no cambie ningún resultado
python ML/test_espejo.py                     # verifica la simetría de espejo del actor y del crítico
```

## :arrows_counterclockwise: Ciclo de simulación (`env.py`)

```mermaid
flowchart LR
    A["Acción de la red"] --> F["Filtro y escala<br/>6–20°"]
    F --> S["Suma a la coreografía<br/>y recorte a topes"]
    S --> PWM["Cuantización PWM"]
    PWM --> V["Caída de tensión<br/>según la corriente"]
    V --> D["Retardo y holgura<br/>de cada servo"]
    D --> PH["Física MuJoCo<br/>5 pasos de 4 ms"]
    PH --> IMU["IMU con sesgo,<br/>ruido y montaje"]
    IMU --> O["Observación"]
    PH --> R["Recompensa"]
```

- **Frecuencias:** la física avanza en pasos de 4 ms y la red actúa a 50 Hz.
- **Choques:** solo los pies chocan con el suelo y entre sí, lo suficiente para el equilibrio.
- **Referencia:** es cinemática; contiene la orientación, la altura y el reparto de peso que implica cada pose con la suela de apoyo plana.
- **Coreografías excluidas del entrenamiento:**
  - `EXCLUDED`: las de levantarse del suelo y aquellas en las que los brazos golpean la mochila.
  - `HELD_OUT`: diez coreografías reservadas para medir la generalización.

### :game_die: Defectos aleatorios (`RANDOM`)

| Parámetro | Rango | Significado |
|---|---|---|
| `speed` | 3.0–9.1 rad/s | Velocidad del servo |
| `torque` | 0.75–1.05 | Escala de par |
| `lash` | 0.026–0.069 rad | Holgura de los engranajes |
| `delay` | 40–96 ms | Retardo de la orden |
| `zero` | ±2° | Error de montaje de cada horn |
| `armature` | 0.5–3.0 × 10⁻⁴ kg·m² | Inercia del motor vista a través de la reductora |
| `mass`, `links` | 0.90–1.12, ±10 % | Escala de masa total y error por pieza |
| `com` | ±6 mm | Desplazamiento del centro de masas |
| `friction` | 0.45–1.10 | Fricción del pie |
| `floor` | 8–30 ms | Constante de tiempo del contacto (baldosa a alfombra) |
| `supply`, `current` | 0.05–0.25 Ω, 3–8 A | Resistencia y límite de corriente de la fuente |
| `mount` | ±3° | Error de montaje del IMU |
| `pwm` | 4.9 µs | Paso del PCA9685 a 50 Hz (~0.47°) |

`IDEAL` representa el mismo robot sin defectos y se usa para separar los fallos del hardware de los fallos de la coreografía.

> [!NOTE]
> Los rangos de los servos son estimaciones y no se han medido sobre un MG90S real. Su identificación en banco de pruebas es el paso previo a la validación en hardware.

## :mortar_board: Entrenamiento (`train.py`)

- **Algoritmo:** PPO de `rsl_rl`, con crítico asimétrico y aumento de datos por simetría izquierda-derecha.
- **Crítico privilegiado (`Env.critic`):** además de la observación de la red recibe 310 valores del simulador que el robot real no puede medir. Cada bloque declara cómo se refleja en el espejo, y `Env.critic_mirror` arma la tabla de simetría a partir de esas declaraciones.

  | Grupo | Valores |
  |---|---|
  | Torso | Vertical real, estimada por el filtro y de referencia; velocidad lineal y angular; centro de masa respecto al torso y al apoyo; altura y su error |
  | Pies | Posición y orientación de cada suela respecto al torso; carga medida y de referencia |
  | Articulaciones | Ángulo, velocidad, error de seguimiento, orden pendiente y esfuerzo de los 18 servos |
  | Recompensa | Los 10 términos del paso y el tiempo restante de la coreografía |
  | Robot aleatorio | Velocidad, par, holgura, retardo, rigidez, armadura y cero de cada servo; masa de cada pieza; masa y centro de masa del torso; fricción y dureza del suelo; montaje y sesgos del IMU; fuente de alimentación y voltaje |
- **Optimizador:** AdamW (`optimizer="adamw"`, decaimiento de pesos 0.01 por defecto de PyTorch).
- **Tasa de aprendizaje adaptativa:** `schedule="adaptive"` la ajusta para mantener la divergencia KL entre políticas cerca de 0.012.
- **Parada temprana:** la red se valida cada 100 iteraciones; tras 10 validaciones seguidas (1000 iteraciones) sin superar la mejor, el entrenamiento se detiene (`--patience`).
- **Exploración:** ruido gaussiano en la acción con desviación aprendida (inicial 0.2, acotada entre 0.03 y 0.4) y un término de entropía de 0.002.
- **Finetuning:** `--finetune` carga solo el actor de un checkpoint; durante las primeras 100 iteraciones el actor queda congelado y solo aprende el crítico, que parte de cero porque la recompensa y sus entradas pueden haber cambiado. Con `--resume --warmup N` se congela el actor N iteraciones para que el crítico se adapte a una recompensa modificada.
- **Validación:** cada 100 iteraciones, 32 robots por coreografía de entrenamiento con semilla fija. Al continuar (`--resume` o `--finetune`), la red de partida se valida primero y es la referencia de `best.npz`; una red nueva solo la reemplaza si la supera en más de 0.3 pts.

#### Recompensa por paso (`Env._score`)

| Término | Peso | Mide |
|---|---|---|
| `posture` | 2.0 | Orientación del torso frente a la coreografía, `exp(-(ángulo/0.15)²)` |
| `balance` | 1.0 | Centro de masa dentro del pie de apoyo |
| `steady` | 0.5 | Giro lento del torso |
| `height` | 0.4 | Altura del torso frente a la coreografía |
| `stepping` | 0.5 | Reparto de carga entre los pies frente a la coreografía |
| `style` | 0.6 | Corrección pequeña sobre la coreografía; se relaja con la inclinación, `× exp(-(ángulo/0.25)²)` |
| `jerk` | −0.25 | Cambios bruscos de la corrección |
| `slip` | −0.3 | Pie de apoyo que resbala |
| `effort` | −0.1 | Par de los servos |
| `impact` | −0.1 | Golpes contra el suelo |
| `drift` | 0.4 | `exp(-(I/0.08)²)`, con `I` la integral con olvido de la inclinación: `I ← λ·I + (1−λ)·ángulo`, `λ = exp(−dt/1 s)`. Castiga la deriva lenta que `posture` no ve; `I` vuelve a 0 en cada reinicio y entra al crítico (311 valores), así que los checkpoints anteriores se continúan con `--finetune`, no con `--resume`. Prueba: `python ML/test_deriva.py` |

Fuera de esos términos se suma `0.5·exp(-(ángulo/0.5)²)` (`UPRIGHT`), que sigue guiando entre 15° y 50°, donde `posture` ya vale casi cero. Una caída (torso a más de 50° o por debajo del 55 % de la altura de referencia) vale −20 y termina el episodio. Para el finetuning de precisión se pasó de −8 a −20, de 0.20 a 0.15 rad en `posture` y de −0.15 a −0.25 en `jerk`: con −8 una caída costaba menos que dos pasos de recompensa.
#### Recompensa PID (`--recompensa pid`, `Env._pid`)

`r = 1.5·P(dts) + 0.5·I(dts) + 1.5·D(dts)`. Cada distribución vale de 0 a 1 y junta varios errores. A cada error se le aplica un núcleo gaussiano `k = exp(-(e/escala)²)`, con piso en 0.05. Después se combinan con `½·(media aritmética + media geométrica)` ponderadas. Las escalas forman un tensor por eje físico. Se fijaron con la física del robot o con la postura fija, no con la red ya entrenada:

- **Inclinación:** escala (0.14, 0.07) rad en (pitch, roll). Es el margen del pie, `0.6·(0.042, 0.021)/0.176` m.
- **Giro:** escala (0.54, 1.07) rad/s en (roll, pitch). Es `ω·margen`, con `ω = √(g/h) = 7.46` 1/s.

| Distribución | Errores |
|---|---|
| **P** | Inclinación; centro de masa fuera del pie; RMS de `q − coreografía` (que ya incluye la corrección de la red); altura |
| **I** | Medias con olvido (τ = 0.3 s y 1 s, por debajo del horizonte de γ = 0.985, que es 1.3 s) de inclinación, articulaciones y altura; resbalón acumulado de los pies apoyados (error en función de la posición) |
| **D** | Inclinación predicha a 0.15 s (≈ 1/ω), con la derivada filtrada a 0.03 s; punto de captura; derivada del error de lazo cerrado del servo (`q − orden`); tirón de la acción; velocidad de giro del torso |

El estado de I y D entra al crítico, que tiene 367 valores. `python ML/audit_pid.py` mide cada error con tres controladores: la postura fija, la exploración inicial de PPO y la red. Para cada error reporta cuántas escalas vale, si el núcleo queda saturado o en el piso, y cuánto avisa de una caída (AUC). Las escalas se revisaron con esta auditoría y con un consejo de cuatro roles. Prueba: `python ML/test_pid.py`.

- **Varias GPU:** con `torchrun`, cada GPU simula robots distintos y los gradientes se promedian.
- **Reparto de coreografías:** la primera GPU practica todas por igual; la segunda dedica más robots a las de menor calidad, con un máximo del 10 % por coreografía.
- **Selección de la red:** se valida cada 100 iteraciones y se conserva la que termina de pie más veces.
- **Exportación:** la red se guarda en el formato de `src/pi/policy.py`, con la misma normalización que usa la Raspberry Pi.

## :bar_chart: Evaluación (`evaluate.py`)

- **Comparación:** los tres controladores (postura fija, PD y red) se prueban con los mismos robots aleatorios.
- **Controlador PD de referencia:** ajusta cadera y tobillo según la inclinación y su velocidad, con 8 ganancias (`pd.npy`) ajustadas por entropía cruzada.
- **`--check`:** verifica que MuJoCo y MuJoCo Warp produzcan tasas de caída equivalentes.

## :cloud: Kaggle (`kaggle/`)

```mermaid
sequenceDiagram
    participant L as launch.py (equipo local)
    participant K as Kaggle
    L->>K: proyecto empaquetado como dataset privado (PLEN2.bin)
    L->>K: run.py con horas y huella del dataset
    K->>K: instala dependencias, entrena en 2 × T4 y evalúa
    K-->>L: red, registros y evaluación (kaggle kernels output)
```

```bash
python ML/kaggle/launch.py --hours 3
python ML/kaggle/launch.py --bench
python ML/kaggle/launch.py --hours 3 --train "--recompensa pid --tilt angles" --nombre plen2-pid
python ML/kaggle/launch.py --hours 3 --train "--recompensa pid --tilt angles" --nombre plen2-pid --semillas 0 1 2   # un notebook por semilla (Kaggle corre 2 GPU a la vez)
python ML/kaggle/launch.py --hours 5.5 --continuar ML/kaggle_out/plen2-pid-s1 --nombre plen2-pid-s1-cont --train "--recompensa pid --tilt angles --seed 1 --iters 2500 --patience 5 --empeora 0.02"   # sigue una corrida; corta si no mejora en 500 iteraciones o cae 2 puntos
python ML/kaggle/launch.py --hours 5.5 --continuar ML/kaggle_out/plen2-pid-s1 --nombre plen2-pid-s1-espejo --train "--recompensa pid --tilt angles --seed 1 --iters 2500 --patience 8 --empeora 0.06 --espejo 0.5"   # misma continuacion con perdida espejo
kaggle kernels logs -f <usuario>/plen2-gpu
kaggle kernels output <usuario>/plen2-gpu -p ML/kaggle_out/<nombre>
```

Requiere la CLI `kaggle` con sesión iniciada. `run_uniforme.py` es una variante con reparto uniforme de coreografías en ambas GPU.

## :open_file_folder: Resultados (`kaggle_out/`)

| Carpeta | Contenido |
|---|---|
| `corrida_precision` | Red principal: finetuning de precisión desde el actor de `corrida_angles` |
| `corrida_angles` | Modo `angles`, 3 h desde cero: registros, calidad por coreografía y evaluación |
| `corrida_imu`, `corrida_imu_fino` | Modo `imu` desde cero y su continuación |
| `corrida_vector_continua` | Modo `vector`, continuación de `corrida_2gpu` |
| `corrida_2gpu` | Red anterior (modo `vector`) |
| `corrida_uniforme` | Variante con reparto uniforme |
| `corrida_1gpu` | Primera corrida con una GPU |

> [!NOTE]
> Las corridas `corrida_2gpu`, `corrida_uniforme` y `corrida_1gpu` se entrenaron con el modelo generado en memoria, a precisión completa. El modelo oficial actual es `src/sim/plen2.xml`, que guarda las medidas con resolución de 0.01 mm. Evaluadas con los mismos 1792 pares (coreografía, robot), las diferencias son de 1 par con postura fija, 6 con PD y 10 con la red, y la tasa media cambia como máximo 0.23 puntos.

### Comparación de modos de inclinación

`comparacion_vector_angles.npz` guarda la evaluación en CPU de las tres redes con los mismos 1792 pares (56 coreografías × 32 robots realistas). Las diferencias se calculan por coreografía (prueba de Wilcoxon e intervalo bootstrap del 95 %):

| Red | De pie, entrenamiento (46) | De pie, nunca vistas (10) |
|---|---|---|
| `angles` | 91.8 % | 94.1 % |
| `vector` continuada | 90.8 % | 94.1 % |
| `vector` anterior | 87.0 % | 92.5 % |

| Comparación (todas las coreografías) | Diferencia | IC 95 % | p |
|---|---|---|---|
| `angles` − `vector` continuada | +0.9 pts | [−0.5, +2.5] | 0.35 |
| `angles` − `vector` anterior | +4.3 pts | [+2.1, +6.9] | 0.0005 |
| `vector` continuada − `vector` anterior | +3.4 pts | [+1.3, +5.7] | 0.002 |

Los dos modos no se distinguen estadísticamente. Se adopta `angles` porque usa menos entradas (158 frente a 165), corrige con menos amplitud (4.1° frente a 4.5° de media) y alcanzó ese nivel en menos iteraciones (1840 frente a 2700).

El modo `imu` (176 entradas: ángulos, giro y aceleración del MPU6050) se entrenó desde cero durante 3 h con el crítico completo de 310 valores (`corrida_imu`, `comparacion_imu.npz`). Esa corrida cambia la entrada del actor y el crítico a la vez, por lo que no aísla el efecto de cada cambio:

| Comparación (todas las coreografías) | Diferencia | IC 95 % | p |
|---|---|---|---|
| `imu` − `angles` | −1.8 pts | [−3.9, +0.2] | 0.10 |
| `imu` − `vector` continuada | −0.9 pts | [−3.6, +1.7] | 0.51 |
| `imu` − `vector` anterior | +2.5 pts | [−0.5, +5.8] | 0.14 |

`imu` queda en 89.9 % (entrenamiento) y 93.1 % (nunca vistas), con 98 % en el robot ideal. Ninguna diferencia es significativa, así que se conserva `angles`. La aceleración no aportó información útil con este presupuesto de entrenamiento; en la evaluación en GPU corrigió con menos amplitud (3.1° de media).

Una continuación de 500 iteraciones de `imu` con KL objetivo 0.008 y entropía 0.001 (`corrida_imu_fino`, `comparacion_imu_fino.npz`) bajó la exploración (std de 0.13 a 0.09) y subió la recompensa, pero no la tasa de robots de pie: 89.3 % en entrenamiento y 92.8 % en nunca vistas. Frente a `angles` queda en −2.3 pts (IC 95 % [−4.5, −0.4], p = 0.023), y frente a `imu` sin refinar en −0.6 pts (p = 0.14). Se conserva `angles`.

El finetuning de precisión (`corrida_precision`, `comparacion_precision.npz`) partió del actor de `angles` con la recompensa actual (caída −20, `posture` a 0.15 rad, `jerk` −0.25) durante 3 h (1600 iteraciones). Mejora la precisión del movimiento, medida en CPU sobre las 56 coreografías con el mismo criterio:

| Métrica | `angles` | Finetuning |
|---|---|---|
| Postura (0.15 rad) | 0.792 | 0.834 |
| Corrección media | 4.03° | 3.24° |
| Tirones | 0.0145 | 0.0092 |
| De pie, entrenamiento | 91.8 % | 90.1 % |
| De pie, nunca vistas | 94.1 % | 94.4 % |

En robots de pie pierde 1.4 pts frente a `angles` (IC 95 % [−2.7, −0.2], p = 0.035). La validación interna llegó al 95.5 %, pero esa cifra sirve para elegir la red y queda sesgada hacia arriba; en la evaluación en GPU marcó 94.0 % y 82.2 %.

Se adopta como `src/pi/policy.npz` por la precisión del movimiento, aceptando esa pérdida en robots de pie.
