# PLEN2 con MG90S, cara OLED y corrección de equilibrio por aprendizaje por refuerzo

Versión del humanoide imprimible [PLEN2](https://github.com/plenprojectcompany/PLEN2) adaptada a:

- **Servos MG90S** en lugar de los originales.
- **Una Raspberry Pi 5** con la shield Freenove FNK0050 (PCA9685, 16 canales); los 2 servos que faltan van al conector de sonar.
- **Una pantalla OLED de 0.96"** en la cabeza, con ojos que reaccionan a lo que hace el robot.
- **Una mochila** que guarda la Pi y la shield.

Encima, una red neuronal pequeña corrige en tiempo real las piernas mientras el robot baila sus coreografías. Así no se cae, aunque los servos sean baratos y tengan holgura y retardo. La red se entrena en simulación (MuJoCo) con GPU gratuitas de Kaggle.

![Mismo robot con defectos: PD (izquierda) contra la red (derecha)](assets/img/pd_vs_rl.png)

> **Estado.** Todo está probado **solo en simulación**. Las piezas no se han impreso, la red no ha corrido en la Raspberry real y los rangos de los servos son supuestos, no medidos. El código de la Pi está probado contra hardware simulado (`src/pi/test_face.py`).

## Inicio rápido: ver una coreografía en el simulador (5 minutos)

```bash
pip install mujoco numpy scipy trimesh manifold3d shapely imageio imageio-ffmpeg
python src/sim/build_model.py          # arma el modelo a partir de las piezas STL
python src/sim/play.py 26              # Twist Dance en una ventana 3D
python src/sim/play.py                 # lista las 64 coreografías
```

Sin pantalla, por ejemplo en un servidor, se puede generar un video:

```bash
MUJOCO_GL=egl python src/sim/play.py 26 --video twist.mp4
```

## Documentación de cada carpeta

El código lleva solo los comentarios imprescindibles; las explicaciones (cableado, calibración, unidades, parámetros, cómo correr cada script) están en el README de cada carpeta:

- [`src/pi/README.md`](src/pi/README.md): programa de la Raspberry, cableado, calibración de servos, OLED e IMU.
- [`src/sim/README.md`](src/sim/README.md): modelo MuJoCo, ejes, masas y servos.
- [`ML/README.md`](ML/README.md): entorno con defectos, entrenamiento, evaluación y Kaggle.
- [`paper/README.md`](paper/README.md): artículo, estadística y scripts que generan sus números.

## Estructura del repositorio

```
src/                    lo que se ejecuta y los datos del robot
  pi/                   programa de la Raspberry Pi 5
    plen.py               mueve el robot: coreografías, centrar, calibrar servos
    policy.py             la red y sus observaciones; el mismo código en la Pi y en la simulación
    policy.npz            red entrenada (pesos en NumPy)
    face.py               ojos de la OLED (SSD1306, I2C 0x3C)
    test_face.py          prueba con I2C simulado
  sim/                  modelo MuJoCo y reproductor de coreografías
  motions/              las 64 coreografías originales de PLEN2 (JSON)
  arduino/              firmware original de PLEN2 (no se usa con la Pi)
assets/                 piezas y medios
  stl/                  piezas originales de PLEN2
  stl-mg90s/            piezas adaptadas al MG90S (build.py las genera)
  stl-oled/             cabeza y barbilla para la OLED
  stl-mochila/          mochila con guías de cables (cables.png: mapa de cableado)
  stl-torso/            versión anterior en caja (descartada)
  stl-mini/             piezas pequeñas de repuesto
  video/                videos de la simulación
  img/                  imágenes
ML/                     todo el entrenamiento
  env.py                miles de robots con defectos aleatorios (MuJoCo / MuJoCo Warp)
  train.py              PPO con rsl_rl, una o dos GPU
  evaluate.py           compara postura fija, PD optimizado y red; ajusta el PD (--tune)
  bench.py              mide la velocidad del simulador
  pd.npy                ganancias del PD de comparación
  kaggle/               lanzadores para entrenar en Kaggle
  kaggle_out/           resultados de las corridas (redes, registros, evaluaciones)
paper/                  artículo (LaTeX IEEE) y scripts que generan sus números y figuras
```

## Robot real

**Piezas.** Imprime las de `assets/stl` y sustituye las que tengan versión en `assets/stl-mg90s`, `assets/stl-oled` y `assets/stl-mochila`. Cada carpeta tiene un `build.py` que las regenera si cambias una medida; mide tus servos y tu OLED con calibre, porque varían según el vendedor.

**Raspberry Pi 5, una sola vez.** Activa I2C con `raspi-config`, añade a `/boot/firmware/config.txt` y reinicia:

```
dtparam=i2c_arm_baudrate=400000
dtoverlay=pwm-pio,gpio=27
dtoverlay=pwm-pio,gpio=22
```

**Comandos** (con `sudo`, desde `src/pi/`):

```bash
python plen.py center                  # servos en posición neutra, para montar las piezas
python plen.py test left_elbow_roll    # mueve un servo 15° a cada lado
python plen.py trim left_elbow_roll 3  # corrige el cero de un servo (se guarda en trims.json)
python plen.py stand                   # de pie
python plen.py 26                      # reproduce una coreografía
python plen.py relax                   # suelta los servos
python face.py demo                    # todas las expresiones de la OLED
```

El orden de los servos en la shield está en `src/pi/plen.py`, y el mapa de cables en `assets/stl-mochila/cables.png`. La OLED va al mismo bus I2C que la shield; el orden de sus 4 pines cambia según el vendedor, así que **léelo en la placa antes de conectar**.

Las coreografías que en la simulación se caen o golpean la mochila están bloqueadas; se pueden forzar con `--force`, sujetando el robot.

Hoy `plen.py` reproduce las coreografías sin la red. Conectar `policy.py` al bucle del robot real es el siguiente paso.

## Entrenamiento (ML)

```bash
pip install torch rsl-rl-lib mujoco-warp           # además de lo del inicio rápido
python ML/train.py --hours 0.1                     # prueba corta en CPU
python ML/evaluate.py                              # compara postura fija, PD y red
python ML/evaluate.py --tune                       # vuelve a ajustar el PD de comparación
```

Para entrenar en Kaggle con dos GPU T4 (30 h gratis por semana) hace falta la CLI de `kaggle` con sesión iniciada:

```bash
python ML/kaggle/launch.py --hours 1.5
kaggle kernels output <usuario>/plen2-gpu -p ML/kaggle_out/<nombre>
```

El método está explicado en el artículo (`paper/main.pdf`):
- la red corrige solo las 12 articulaciones de las piernas, con un límite de 6 a 20° y usando únicamente el IMU;
- se entrena con miles de robots, cada uno con sus propios defectos (retardo, holgura, fuerza, caída de voltaje, PWM, masas, suelo);
- una GPU practica todas las coreografías por igual y la otra insiste en las que peor salen.

## Artículo

```bash
cd paper
python analisis/resultados.py      # evalúa en CPU (unos 12 min) y escribe results.tex
python figs.py                      # figuras
latexmk -pdf main.tex               # versión anónima para la revisión
pdflatex -jobname=main_final "\def\FINAL{}\input{main}"   # versión con autores
```

## Créditos

Basado en [PLEN2](https://github.com/plenprojectcompany/PLEN2) de PLEN Project Company Inc. (modelo 3D: Takuya Kamura, Naohiro Hayaishi, Naoki Iwamaru; firmware: Kazuyuki Takase, Naohiro Hayaishi; estructura de movimientos: Naohiro Hayaishi, Natsuo Akazawa, Sho Suzuki). El firmware original tiene licencia MIT (`src/arduino/LICENSE.md`).

Las leyes de PLEN siguen vigentes:

1. PLEN must not fight.
2. PLEN must not give someone a feeling of discomfort.
3. PLEN must be able to inherit its characteristics.
