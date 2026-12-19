# :robot: PLEN2 MG90S

Humanoide imprimible basado en [PLEN2](https://github.com/plenprojectcompany/PLEN2), adaptado a servos MG90S, controlado por una Raspberry Pi 5 y equipado con una pantalla OLED expresiva. Una red neuronal entrenada por aprendizaje por refuerzo corrige en tiempo real la postura de las piernas durante las coreografías, para compensar la holgura, el retardo y la falta de par de los servos de bajo costo.

> [!NOTE]
> El sistema está validado en simulación (MuJoCo). La fabricación de las piezas y las pruebas sobre el robot físico están pendientes.

![Mismo robot simulado con controlador PD (izquierda) y con la red residual (derecha)](assets/img/pd_vs_rl.png)

## :sparkles: Características

| | Componente | Descripción |
|---|---|---|
| :gear: | Servos MG90S | 18 servos: 12 en las piernas y 6 en los brazos, con piezas adaptadas a sus medidas. |
| :computer: | Raspberry Pi 5 | Ejecuta las coreografías y la red de corrección en NumPy. |
| :electric_plug: | Shield Freenove FNK0050 | PCA9685 de 16 canales; los 2 servos restantes usan el conector de sonar. |
| :eyes: | OLED 0.96" | Ojos animados que reaccionan a la coreografía, a la inclinación y a las caídas. |
| :school_satchel: | Mochila | Aloja la Pi y la shield, con guías para el cableado de los 18 servos. |
| :brain: | Red residual | Corrige solo las piernas, en un margen acotado, usando únicamente el IMU. |
| :video_game: | Simulación | Modelo MuJoCo generado a partir de las piezas impresas, con defectos aleatorios de servos, fuente y suelo. |

## :electric_plug: Arquitectura del hardware

```mermaid
flowchart LR
    PI["Raspberry Pi 5<br/>plen.py · policy.py · face.py"]
    SH["Shield FNK0050<br/>PCA9685 · I2C 0x40"]
    IMU["MPU6050<br/>I2C 0x68"]
    OLED["OLED SSD1306<br/>I2C 0x3C"]
    S16["16 servos MG90S<br/>piernas, codos y hombros (roll)"]
    S2["2 servos MG90S<br/>hombros (pitch)"]
    BAT["Portapilas 2 × 18650"]

    PI -- "I2C" --> SH
    PI -- "I2C" --> IMU
    PI -- "I2C (hilo propio)" --> OLED
    SH -- "PWM 50 Hz × 16" --> S16
    PI -- "PWM GPIO 27 / 22" --> S2
    BAT --> SH
```

## :rocket: Inicio rápido en simulación

Requisitos: Python 3.10 o superior.

```bash
pip install mujoco numpy scipy trimesh manifold3d shapely imageio imageio-ffmpeg
python src/sim/build_model.py        # genera src/sim/plen2.xml a partir de las piezas
python src/sim/play.py               # lista las 64 coreografías
python src/sim/play.py 26            # reproduce la coreografía 26 en el visor 3D
```

En equipos sin pantalla, el visor se sustituye por un video:

```bash
MUJOCO_GL=egl python src/sim/play.py 26 --video twist.mp4
```

## :file_folder: Estructura del repositorio

```text
src/
├── pi/          Programa de la Raspberry Pi: movimiento, red de corrección y pantalla
├── sim/         Modelo MuJoCo y reproductor de coreografías
└── motions/     64 coreografías originales de PLEN2 (JSON)
assets/
├── stl/         Piezas originales de PLEN2
├── stl-mg90s/   Piezas adaptadas al MG90S
├── stl-oled/    Cabeza y barbilla para la pantalla OLED
├── stl-mochila/ Mochila con guías de cableado
├── stl-torso/   Torso tipo caja (versión anterior)
├── stl-mini/    Piezas pequeñas de repuesto
├── img/         Imágenes
└── video/       Videos de simulación
ML/
├── env.py       Entorno con miles de robots y defectos aleatorios
├── train.py     Entrenamiento PPO (rsl_rl), una o dos GPU
├── evaluate.py  Comparación entre postura fija, controlador PD y red
├── kaggle/      Lanzadores para entrenar en Kaggle
└── kaggle_out/  Resultados de las corridas de entrenamiento
```

## :hammer_and_wrench: Montaje

1. Imprimir las piezas de `assets/stl`, sustituyendo las que tienen versión en `assets/stl-mg90s`, `assets/stl-oled` y `assets/stl-mochila`.
2. Medir con calibre los servos y el módulo OLED antes de imprimir: las dimensiones varían según el fabricante.
3. Cablear los servos según [`src/pi/README.md`](src/pi/README.md) y el mapa [`assets/stl-mochila/cables.png`](assets/stl-mochila/cables.png).
4. Calibrar la posición neutra de cada servo con los comandos `center`, `test` y `trim`.

> [!WARNING]
> El orden de los cuatro pines del módulo OLED (VCC, GND, SCL, SDA) cambia según el fabricante. Debe verificarse en la serigrafía de la placa antes de conectarlo.

## :joystick: Uso en la Raspberry Pi

Configuración inicial, una sola vez: activar I2C con `raspi-config`, añadir estas líneas a `/boot/firmware/config.txt` y reiniciar.

```ini
dtparam=i2c_arm_baudrate=400000
dtoverlay=pwm-pio,gpio=27
dtoverlay=pwm-pio,gpio=22
```

Comandos principales, ejecutados con `sudo` desde `src/pi/`:

```bash
python plen.py center                  # servos en posición neutra
python plen.py test left_elbow_roll    # mueve un servo ±15°
python plen.py trim left_elbow_roll 3  # corrige el cero de un servo (trims.json)
python plen.py stand                   # postura de pie
python plen.py 26                      # reproduce una coreografía
python plen.py relax                   # libera los servos
python face.py demo                    # muestra todas las expresiones de la OLED
```

Las coreografías que en simulación provocan caídas o choques con la mochila están bloqueadas; pueden forzarse con `--force`, sujetando el robot.

> [!IMPORTANT]
> `plen.py` reproduce las coreografías sin la red de corrección. La integración de `policy.py` en el bucle del robot físico está pendiente.

## :brain: Control por aprendizaje por refuerzo

La red no genera el movimiento: suma una corrección acotada (6° a 20°) a las 12 articulaciones de las piernas. Los brazos siguen la coreografía sin cambios. La única entrada sensorial es el IMU; los servos no informan su posición.

```mermaid
flowchart LR
    C["Coreografía<br/>(18 articulaciones)"] -- "q_ref(t)" --> SUM(("+"))
    C -- "vista previa<br/>+0.1 s, +0.24 s" --> OBS["Observación<br/>(165 valores)"]
    IMU["IMU"] -- "inclinación y giro" --> OBS
    OBS --> NET["Red MLP<br/>256 × 128"]
    NET -- "corrección<br/>filtrada y acotada" --> SUM
    SUM -- "recorte a topes<br/>mecánicos" --> SRV["Servos"]
    SRV --> ROBOT["Robot"] --> IMU
```

El entrenamiento usa miles de robots simulados, cada uno con sus propios defectos: velocidad, par, holgura y retardo de cada servo, caída de tensión de la fuente, cuantización del PWM, errores de masa, fricción, dureza del suelo y ruido del IMU.

```mermaid
flowchart TB
    R["Robots con defectos aleatorios"] --> G0["GPU 0<br/>todas las coreografías por igual"]
    R --> G1["GPU 1<br/>más práctica en las peores"]
    G0 --> SIM["MuJoCo Warp"]
    G1 --> SIM
    SIM -- "solo IMU" --> A["Actor"]
    SIM -- "estado completo" --> CR["Crítico"]
    A --> PPO["PPO<br/>gradientes promediados"]
    CR --> PPO
    SIM -- "calidad por coreografía" --> G1
    PPO --> V["Validación cada 100 iteraciones"] --> P["src/pi/policy.npz"]
```

```bash
pip install torch rsl-rl-lib mujoco-warp
python ML/train.py --hours 0.1          # prueba corta en CPU
python ML/evaluate.py                   # compara postura fija, PD y red
python ML/kaggle/launch.py --hours 1.5  # entrenamiento en dos GPU T4 de Kaggle
```

## :test_tube: Pruebas

```bash
python ML/test_regresion.py                          # falla si cambia un solo resultado numérico
cd src/pi && python test_face.py && python plen.py check
```

## :books: Documentación por módulo

| Módulo | Contenido |
|---|---|
| [`src/pi`](src/pi/README.md) | Cableado, calibración de servos, pantalla OLED, IMU y parámetros de la red |
| [`src/sim`](src/sim/README.md) | Modelo MuJoCo: ejes, masas, servos y choques |
| [`ML`](ML/README.md) | Entorno con defectos, entrenamiento, evaluación y Kaggle |

## :page_facing_up: Licencia y créditos

Basado en [PLEN2](https://github.com/plenprojectcompany/PLEN2) de PLEN Project Company Inc.:
- **Modelo 3D:** Takuya Kamura, Naohiro Hayaishi y Naoki Iwamaru.
- **Firmware:** Kazuyuki Takase y Naohiro Hayaishi.
- **Estructura de movimientos:** Naohiro Hayaishi, Natsuo Akazawa y Sho Suzuki.

El firmware original se distribuye con licencia MIT ([`LICENSE-PLEN2.md`](LICENSE-PLEN2.md)).

Leyes de PLEN:

1. PLEN must not fight.
2. PLEN must not give someone a feeling of discomfort.
3. PLEN must be able to inherit its characteristics.
