# src/pi: programa de la Raspberry Pi 5

[← README principal](../../README.md)

| Archivo | Qué hace |
|---|---|
| `plen.py` | Mueve el robot: lista y reproduce coreografías, centra, prueba y calibra servos. |
| `policy.py` | Observaciones, filtro de inclinación y red. El mismo código corre en la Pi y en la simulación (`ML/`). |
| `policy.npz` | Pesos de la red entrenada. |
| `face.py` | Ojos de la OLED. |
| `test_face.py` | Prueba `plen.py` + `face.py` sin hardware. |

## Preparación (una sola vez)

Activa I2C con `raspi-config`, añade a `/boot/firmware/config.txt` y reinicia:

```
dtparam=i2c_arm_baudrate=400000
dtoverlay=pwm-pio,gpio=27
dtoverlay=pwm-pio,gpio=22
```

Ejecuta con `sudo`: los pines 27 y 22 se manejan desde `/sys/class/pwm`.

## plen.py

```bash
python plen.py                        # lista las coreografías
python plen.py center                 # servos en posición neutra, para montar las piezas
python plen.py test left_elbow_roll   # mueve un servo 15° a cada lado
python plen.py trim left_elbow_roll 3 # corrige el cero de un servo, en grados (se guarda en trims.json)
python plen.py stand                  # de pie, con la postura que compensa el peso de la mochila
python plen.py 26                     # reproduce la coreografía 26
python plen.py relax                  # suelta los servos
python plen.py check                  # revisa todas las coreografías sin mover nada (en cualquier PC)
```

**Cableado.** Los 16 canales de la shield FNK0050 (PCA9685, I2C `0x40`) siguen el orden de las ranuras del peine de la mochila, de arriba abajo: `shoulder_roll, elbow_roll, thigh_yaw, thigh_roll, thigh_pitch, knee_pitch, foot_pitch, foot_roll`. La fila de la derecha del robot va del puerto 7 (arriba) al 0; la de la izquierda, del 8 (arriba) al 15. Los dos `shoulder_pitch` van al conector SONAR: TRIG (GPIO 27) a la izquierda y ECHO (GPIO 22) a la derecha. Mapa de cables: [`assets/stl-mochila/cables.png`](../../assets/stl-mochila/cables.png).

**Calibración del MG90S.** Compruébala con `test`. Si un servo gira al revés o no llega a 15°, cambia estas constantes:

| Constante | Valor | Significado |
|---|---|---|
| `US_PER_DEG` | 10.5 | microsegundos de pulso por grado |
| `DIRECTION` | -1 | en PLEN2, ángulo positivo = pulso más corto |
| `LIMIT` | 88 | grados a cada lado del centro del servo |
| `HOME` | dict | centro del recorrido de cada articulación (lado izquierdo; el derecho es simétrico), para que quepa en el servo |

**Postura y ritmo** (los que mejor funcionan en la simulación con la Pi y la shield en la mochila):
- `LEAN` es el lado izquierdo; el derecho es simétrico.
- `STEP_MS = 32`, igual que el firmware original (`Motion.h`).
- `LOOPS = 3` vueltas para las coreografías de bucle infinito.
- `MIRROR`: girar a la derecha se hace como el giro a la izquierda en espejo, porque el original se cae.
- `UNSAFE`: en la simulación se caen, o un brazo o una pierna golpea la mochila. Solo se ejecutan con `--force`.

`targets()` interpola cada 32 ms como `MotionController.cpp` del firmware, con la postura ya corregida.

**Arranque del PCA9685:** se duerme para poder cambiar la frecuencia, se fija a 50 Hz (prescaler 121) y se despierta con escritura en bloque. Los servos se mueven de uno en uno al adoptar una postura, para no pedir toda la corriente a la vez.

## face.py: ojos en la OLED

Pantalla de 0.96" (SSD1306, 128×64, I2C `0x3C`) en el mismo bus que la shield: SDA = GPIO2, SCL = GPIO3, 3.3 V y GND. **El orden de los 4 pines cambia según el vendedor** (GND-VCC-SCL-SDA o VCC-GND-SCL-SDA): léelo en la placa antes de conectar.

```bash
python face.py demo       # recorre todas las expresiones en la pantalla
python face.py preview    # guarda assets/img/face_preview.png (en cualquier PC)
```

- **Expresión:** sale de palabras del nombre de la coreografía (`BY_NAME`); manda la primera que coincide. Las que no coinciden (caminar, cajas, pasos) ponen `focused`.
- **Mirada:** sale de lo que mandan las caderas (signos medidos en el simulador). Con los pies apoyados, `roll izq + roll der > 0` inclina el torso a la izquierda del robot, que en la pantalla es la derecha. `pitch izq − pitch der > 0` lo inclina hacia delante, como en una reverencia, y entonces mira abajo.
- **IMU (MPU6050, `0x68`, solo acelerómetro):** cara preocupada a más de 25° y mareada a más de 50° (caído). Se lee cada 4 pasos, que basta para la cara. Si la OLED o el IMU no están, el robot funciona igual.
- **Parámetros de las expresiones:** `open` es la apertura del ojo; `brow` es el párpado inclinado (+ decidido, − preocupado); `smile` dibuja un arco ^.
- **Hilo propio a `FPS = 12`:** una pantalla entera ocupa unos 23 ms del bus I2C que comparten los servos, así que solo se envían las filas de 8 píxeles que cambiaron, en trozos de 32 bytes (el límite de smbus).
- **Al cerrar** deja dibujada la última expresión; la pantalla la conserva sin el programa.
- `ROTATE = True` si la pantalla queda al revés en la cabeza.

## policy.py

- **IMU (MPU6050) en la shield, dentro de la mochila:** X del sensor = izquierda del robot, Y = abajo, Z = atrás. De pie y quieto, el sensor lee Y = −1 g.
- **Inclinación:** el giroscopio se corrige poco a poco con el acelerómetro; en golpes y sacudidas manda el giroscopio.
- `DT = 0.02` s (50 Hz, como los pulsos de los servos). Todo funciona por lotes `(robots, ...)`; en el robot real, `robots = 1`.

Cambiar cualquiera de estas constantes obliga a **reentrenar la red**:

| Constante | Significado |
|---|---|
| `LEGS`, `MAX_FIX` | articulaciones que corrige la red y su corrección máxima en grados; los brazos no se tocan |
| `STOPS` | grados (pierna izquierda) donde chocan las piezas impresas, con 1–2° de margen; la derecha lleva el signo cambiado |
| `SMOOTH = 0.5` | filtro de la acción (0 = sin filtro) |
| `PREVIEW = (0, 5, 12)` | pasos de coreografía que ve la red: ahora, +0.1 s y +0.24 s |
| `HISTORY = 6` | pasos de IMU y acciones que recuerda (0.12 s) |

## test_face.py

Sustituye `smbus` por uno falso que registra a qué dirección escribe cada hilo. Comprueba tres cosas: que el hilo del robot solo habla con `0x40` y `0x68` y el de la cara solo con `0x3C`; que la expresión cambia con la coreografía; y que la cara pasa a preocupada o mareada al inclinar el IMU.
