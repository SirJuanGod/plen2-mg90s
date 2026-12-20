# :computer: src/pi: programa de la Raspberry Pi 5

[:arrow_left: Volver al README principal](../../README.md)

| Archivo | Función |
|---|---|
| `plen.py` | Reproduce coreografías; centra, prueba y calibra servos. |
| `policy.py` | Observaciones, estimación de inclinación y red de corrección. El mismo código se ejecuta en la Pi y en la simulación. |
| `policy.npz` | Pesos de la red entrenada. |
| `face.py` | Ojos animados en la pantalla OLED. |
| `test_face.py` | Prueba de `plen.py` y `face.py` con un bus I2C simulado. |

## :wrench: Configuración inicial

Activar I2C con `raspi-config`, añadir estas líneas a `/boot/firmware/config.txt` y reiniciar:

```ini
dtparam=i2c_arm_baudrate=400000
dtoverlay=pwm-pio,gpio=27
dtoverlay=pwm-pio,gpio=22
```

Los programas se ejecutan con `sudo`, porque los pines 27 y 22 se controlan desde `/sys/class/pwm`.

## :joystick: Comandos

```bash
python plen.py                        # lista las coreografías
python plen.py center                 # servos en posición neutra, para el montaje
python plen.py test left_elbow_roll   # mueve un servo ±15°
python plen.py trim left_elbow_roll 3 # corrige el cero de un servo, en grados (trims.json)
python plen.py stand                  # postura de pie compensada por el peso de la mochila
python plen.py 26                     # reproduce la coreografía 26
python plen.py relax                  # libera los servos
python plen.py check                  # revisa las coreografías sin hardware
python face.py demo                   # recorre las expresiones de la pantalla
python face.py preview                # genera assets/img/face_preview.png sin hardware
```

## :electric_plug: Cableado

```mermaid
flowchart TB
    subgraph SH["Shield FNK0050 (PCA9685, I2C 0x40)"]
        R["Puertos 7 → 0<br/>lado derecho, de arriba abajo"]
        L["Puertos 8 → 15<br/>lado izquierdo, de arriba abajo"]
    end
    subgraph SONAR["Conector SONAR"]
        T["TRIG · GPIO 27<br/>left_shoulder_pitch"]
        E["ECHO · GPIO 22<br/>right_shoulder_pitch"]
    end
```

En cada lado, los puertos siguen el orden de las ranuras del peine de la mochila, de arriba abajo:

| Posición | Articulación |
|---|---|
| 1 | `shoulder_roll` |
| 2 | `elbow_roll` |
| 3 | `thigh_yaw` |
| 4 | `thigh_roll` |
| 5 | `thigh_pitch` |
| 6 | `knee_pitch` |
| 7 | `foot_pitch` |
| 8 | `foot_roll` |

Mapa de cables: [`assets/stl-mochila/cables.png`](../../assets/stl-mochila/cables.png).

## :straight_ruler: Calibración del servo

La calibración se verifica con `test`. Si un servo gira en sentido contrario o no alcanza los 15°, se ajustan estas constantes de `plen.py`:

| Constante | Valor | Significado |
|---|---|---|
| `US_PER_DEG` | `10.5` | Microsegundos de pulso por grado |
| `DIRECTION` | `-1` | En PLEN2, un ángulo positivo corresponde a un pulso más corto |
| `LIMIT` | `88` | Grados máximos a cada lado del centro del servo |
| `HOME` | `dict` | Centro del recorrido de cada articulación (lado izquierdo; el derecho es simétrico) |

Parámetros de postura y ritmo:

| Constante | Significado |
|---|---|
| `LEAN` | Inclinación que compensa el peso de la mochila (lado izquierdo; el derecho es simétrico) |
| `STEP_MS = 32` | Intervalo entre fotogramas, igual que el firmware original |
| `LOOPS = 3` | Repeticiones de las coreografías de bucle infinito |
| `MIRROR` | Giros a la derecha ejecutados como el giro a la izquierda en espejo |
| `UNSAFE` | Coreografías que en simulación caen o golpean la mochila; requieren `--force` |

El PCA9685 se configura a 50 Hz. Al adoptar una postura, los servos se mueven de uno en uno para limitar el pico de corriente.

## :eyes: Pantalla OLED

Módulo de 0.96" con controlador SSD1306 (128 × 64, I2C `0x3C`), conectado al mismo bus que la shield: SDA en GPIO2, SCL en GPIO3, 3.3 V y GND.

```mermaid
sequenceDiagram
    participant M as Hilo principal (plen.py)
    participant F as Hilo de la cara (face.py)
    participant B as Bus I2C
    M->>B: servos (0x40), cada 32 ms
    M->>B: IMU (0x68), cada 4 pasos
    M-->>F: expresión y dirección de la mirada
    loop 12 cuadros por segundo
        F->>B: filas modificadas de la pantalla (0x3C)
    end
```

| Entrada | Reacción |
|---|---|
| Nombre de la coreografía | Expresión: feliz al bailar, concentrada al caminar, decidida al patear |
| Inclinación ordenada por las caderas | La mirada sigue el desplazamiento del torso |
| IMU por encima de 25° | Expresión preocupada |
| IMU por encima de 50° | Expresión de mareo (caída) |
| Comando `relax` | Ojos cerrados |

La pantalla se actualiza en un hilo con su propio acceso al bus y envía solo las filas que cambian. Si la pantalla queda invertida en la cabeza, se cambia `ROTATE = True` en `face.py`. Sin pantalla o sin IMU, el robot funciona igual.

## :brain: Red de corrección (`policy.py`)

El IMU (MPU6050) va en la shield, dentro de la mochila: X del sensor apunta a la izquierda del robot, Y hacia abajo y Z hacia atrás. Con el robot de pie y quieto, el sensor mide Y = −1 g. La inclinación se estima con el giroscopio, corregido gradualmente con el acelerómetro.

La inclinación llega a la red de una de dos formas, según el modo con que se entrenó (guardado en `policy.npz` y aplicado automáticamente por `Observer`):

| Modo | Entrada de inclinación | Giroscopio |
|---|---|---|
| `vector` | Vertical estimada en ejes del robot (3 valores) | Ejes del robot |
| `angles` | Inclinación adelante/atrás (giro sobre X del sensor) y lateral (giro sobre Z del sensor), en radianes | Ejes del MPU6050 |
| `imu` | Igual que `angles`, más la aceleración medida en ejes del MPU6050 (en g) | Ejes del MPU6050 |

La red incluida en `policy.npz` usa el modo `angles` (158 entradas) y viene del finetuning de precisión (`ML/kaggle_out/corrida_precision`). La comparación entre modos está en [ML/README.md](../../ML/README.md#comparación-de-modos-de-inclinación).

Modificar cualquiera de estas constantes requiere reentrenar la red:

| Constante | Significado |
|---|---|
| `LEGS`, `MAX_FIX` | Articulaciones corregidas y corrección máxima en grados |
| `STOPS` | Ángulos de choque entre piezas impresas, con 1–2° de margen |
| `SMOOTH = 0.5` | Filtro de la acción |
| `PREVIEW = (0, 5, 12)` | Fotogramas de coreografía observados: actual, +0.1 s y +0.24 s |
| `HISTORY = 6` | Pasos de IMU y acciones en memoria (0.12 s) |
