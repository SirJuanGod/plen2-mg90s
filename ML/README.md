# :brain: ML: entrenamiento y evaluación

[:arrow_left: Volver al README principal](../README.md)

```bash
python ML/train.py --hours 1                 # guarda la mejor red en src/pi/policy.npz
python ML/train.py --hours 1 --resume        # continúa desde ML/runs/<name>/last.pt
python ML/train.py --hours 1 --desde red.npz # parte de una red exportada
torchrun --standalone --nproc_per_node=2 ML/train.py --hours 1
python ML/evaluate.py                        # postura fija, controlador PD y red con los mismos robots
python ML/evaluate.py --tune                 # reajusta las ganancias del PD
python ML/evaluate.py --check                # compara MuJoCo y MuJoCo Warp
torchrun --standalone --nproc_per_node=2 ML/bench.py --envs 8192
python ML/test_regresion.py --guardar        # registra las salidas de referencia
python ML/test_regresion.py                  # verifica que no cambie ningún resultado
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

- **Algoritmo:** PPO de `rsl_rl`, con crítico asimétrico (el crítico recibe el estado completo del simulador) y aumento de datos por simetría izquierda-derecha.
- **Varias GPU:** con `torchrun`, cada GPU simula robots distintos y los gradientes se promedian.
- **Reparto de coreografías:** la primera GPU practica todas por igual; la segunda dedica más robots a las de menor calidad, con un máximo del 10 % por coreografía.
- **Arranque desde una red (`--desde`):** la red `.npz` es la marca a superar y, durante las primeras 15 iteraciones, solo aprende el crítico.
- **Selección de la red:** se valida cada 100 iteraciones (`--validar`) y se conserva la que termina de pie más veces.
- **Exportación:** la red se guarda en el formato de `src/pi/policy.py`, con la misma normalización que usa la Raspberry Pi.

## :zap: Entrenamiento con gradientes (`nabla.py`, experimental)

```bash
bash ML/nabla_setup.sh                                                   # una vez: crea ~/.venvs/plen2-nabla
~/.venvs/plen2-nabla/bin/nabla ML/nabla.py --minutos 10 --name nabla     # guarda ML/runs/nabla/last.npz
```

- **Algoritmo:** versión propia y reducida de [NablaPO](https://arxiv.org/abs/2611.39503) en PyTorch; no es la librería de los autores. Los gradientes de la física vienen de [NablaEngine](https://github.com/sailab-ai/NablaEngine).
- **Diferencias con `env.py`:** suela en forma de caja, fricción piramidal, sin choque entre los pies ni error de masa por pieza (medido: no cambian las caídas) y sin los premios `stepping`, `effort` e `impact`. Por eso la red se mide siempre con `evaluate.py`.
- **GPU:** NablaEngine pide capacidad 7.0; en la Quadro P400 (6.1) funciona con la emulación que instala `nabla_setup.sh`.
- **`src/pi/policy.npz`:** este script no lo modifica.

### :ghost: Entrenamiento contra el fantasma (`fantasma.sh`)

El fantasma es el mismo robot haciendo la coreografía perfecta. En cada paso se mide la distancia entre 8 puntos del robot (torso, brazos, rodillas y suelas) y los del fantasma, vistos desde su pie de apoyo y sin contar el rumbo; el término `ghost` es el de más peso de la recompensa. `best.npz` se elige por la **nota** (0 a 1): baja al alejarse del fantasma y vale 0 después de caerse. `evaluate.py` muestra también `error_fantasma_mm`.

```bash
bash ML/fantasma.sh fantasma 256,128   # NablaPO parejo y después PPO; nombre y neuronas por capa
```

Usa los JSON de `src/motions_corregidas` (variable `PLEN_COREOGRAFIAS`), no los de `src/motions`: sin choques entre piezas y con el peso llevado al pie de apoyo antes de levantar el otro. Sin red, el robot perfecto termina de pie las 62; con los originales caen 19. Solo quedan fuera 58 y 59, que empiezan en el suelo. Una red entrenada así debe usarse con esos mismos JSON.

### :mortar_board: Red desde cero con currículo (`curriculo.sh`)

NablaPO (AdamW, ReLU) empieza con las 14 coreografías más fáciles y abre 7 más cuando domina las abiertas o vence su plazo; después PPO (AdamW) afina con todas. Ambas etapas paran si la validación deja de mejorar (`--paciencia`). `best.npz` de NablaPO solo compara redes que ya practican todas las coreografías, y PPO parte de `last.npz`: es peor en la media que `best.npz`, pero ya resuelve parte de los equilibrios sobre un pie (28, 2A, 2B, 2D), que PPO tarda mucho en descubrir. Con `bash ML/curriculo.sh parejo parejo`, NablaPO practica todas por igual desde el principio, sin currículo; PPO sigue dando más robots a las que peor salen. No toca `src/pi/policy.npz`; la comparación final queda en `ML/runs/curriculo_evaluacion.txt`. Las redes ReLU llevan la marca `relu` en su `.npz` y `policy.py` la reconoce.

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
kaggle kernels logs -f <usuario>/plen2-gpu
kaggle kernels output <usuario>/plen2-gpu -p ML/kaggle_out/<nombre>
```

Requiere la CLI `kaggle` con sesión iniciada. `run_uniforme.py` es una variante con reparto uniforme de coreografías en ambas GPU.

## :open_file_folder: Resultados (`kaggle_out/`)

| Carpeta | Contenido |
|---|---|
| `corrida_2gpu` | Red principal: registros, calidad por coreografía y evaluación |
| `corrida_uniforme` | Variante con reparto uniforme |
| `corrida_1gpu` | Primera corrida con una GPU |

> [!NOTE]
> Las corridas de `kaggle_out/` se entrenaron con el modelo generado en memoria, a precisión completa. El modelo oficial actual es `src/sim/plen2.xml`, que guarda las medidas con resolución de 0.01 mm. Evaluadas con los mismos 1792 pares (coreografía, robot), las diferencias son de 1 par con postura fija, 6 con PD y 10 con la red, y la tasa media cambia como máximo 0.23 puntos.

## Pies separados

El termino `feet` (peso -2) castiga que las dos suelas queden a menos de 4 mm (`APART` en `env.py`); la distancia sale del contorno
convexo de cada pie (`clearance`) y es la misma en PPO y en NablaPO. En la nota, un paso con los pies tocandose cuenta cero, y
`evaluate.py` imprime `pies_juntos`, la fraccion del tiempo en que se tocan. Las notas anteriores a este cambio no son comparables.

`bash ML/pies.sh NOMBRE RED.npz` afina una red ya entrenada con los JSON de `src/motions_corregidas_v2`: NablaPO y, desde sus pesos,
PPO con `--parejo` (todas las coreografias por igual, sin la mitad dedicada a las peores).

## Fidelidad a la coreografía

La recompensa la manda el fantasma, que espera 140 ms (`LATE`) a que lleguen los servos; 10 de sus 11.2 puntos son:

- `ghost` (6): distancia de 8 puntos del cuerpo al fantasma, con escalas de 6, 15 y 50 mm. Mitad promedio y mitad **el peor punto**.
- `legs` (2): ángulos de las piernas (`TRUE`, 3°).
- `pace` (2): velocidad de las piernas (`PACE`, 0.3 rad/s), para que no suavice.

El resto solo desempata. La nota es mitad `ghost`, un cuarto `legs` y un cuarto `pace`; las anteriores a este cambio no son comparables. `src/motions_fieles` tiene los
JSON corregidos a la velocidad original (salvo 15, 18 y 4C, que a esa velocidad se caen) y con el pie más alto que en `motions_corregidas_v2`.

`PLEN_COREOGRAFIAS=$PWD/src/motions_fieles bash ML/pies.sh fiel ML/runs/pies_ppo/best.npz`
