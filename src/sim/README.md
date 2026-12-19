# :video_game: src/sim: modelo MuJoCo

[:arrow_left: Volver al README principal](../../README.md)

```mermaid
flowchart LR
    STL["assets/stl*<br/>mallas de las piezas"] --> X["plen2.xml<br/>modelo completo"]
    X --> P["play.py<br/>visor, video y revisión"]
    X --> E["ML/env.py<br/>entrenamiento"]
    M["src/motions"] --> P
    M --> E
```

`plen2.xml` es la definición completa del robot en formato MJCF: posición y orientación de cada pieza, masas, servos, articulaciones, actuadores, sitio del IMU y sensores. Las piezas se cargan como mallas desde `assets/`.

```bash
python play.py                     # lista las coreografías
python play.py 26                  # visor 3D con la coreografía 26, en bucle
python play.py 26 --video x.mp4    # video; sin pantalla: MUJOCO_GL=egl
python play.py --check             # detecta caídas y choques con la mochila en todas las coreografías
```

## :compass: Flechas del IMU

El visor y los videos de `play.py` dibujan dos flechas con origen en el IMU:

| Flecha | Dirección |
|---|---|
| :red_circle: Roja | Eje Z del MPU6050 tal como está montado en la shield (apunta hacia atrás del robot) |
| :green_circle: Verde | Vertical estimada por `src/pi/policy.py`: lectura del giroscopio y el acelerómetro, conversión con `SENSOR_TO_ROBOT` y filtro `Tilt` a 50 Hz |

Con la conversión y el filtro correctos, la flecha verde apunta hacia arriba aunque el robot se incline. `play.py --check` lo verifica en cada coreografía que termina de pie (tolerancia de 10°). Ejemplo: [`assets/video/imu_flechas.mp4`](../../assets/video/imu_flechas.mp4).

## :triangular_ruler: Convenciones

| Elemento | Convención |
|---|---|
| Ejes del robot | x hacia adelante, y hacia la izquierda, z hacia arriba |
| Unidades | milímetros y gramos en las piezas; SI en MuJoCo |
| Sentido de giro y postura inicial | Los del editor de movimientos oficial de PLEN2 |
| Posiciones de las articulaciones | Medidas en los agujeros y pivotes de los propios STL |
| Rutas de las piezas | Relativas (`../../assets`), lo que permite mover la carpeta |

## :straight_ruler: Medidas y masas

Todas las medidas están en `plen2.xml`, en metros y kilogramos, con resolución de 0.01 mm. La masa de cada pieza impresa corresponde a su volumen por la densidad del PLA; los servos, la batería, la shield, la Pi y la OLED se modelan como cajas con su masa. Al modificar una pieza, su STL y su entrada en `plen2.xml` deben actualizarse juntos desde el mismo modelo CAD.

## :gear: Servo y masas

| Parámetro | Valor | Origen |
|---|---|---|
| Par del MG90S a 4.8 V | 1.8 kg·cm | Hoja de datos |
| Velocidad | 0.10 s / 60° | Hoja de datos |
| Densidad del PLA | 1.1 × 10⁻³ g/mm³ | Estimada (paredes finas, casi macizo) |
| Shield FNK0050 | 35 g | Estimada |
| Portapilas 2 × 18650 | 109 g | Estimada |
| Raspberry Pi 5 con disipador | 70 g | Estimada |

> [!TIP]
> Las masas son estimaciones. Para mejorar la fidelidad de la simulación, conviene pesar el robot ensamblado y ajustar el atributo `mass` de los elementos correspondientes en `plen2.xml`.

## :boom: Choques

Todas las piezas chocan con el suelo y una pierna con la otra; no se modelan choques entre brazos y cuerpo. `play.py --check` mide por separado, en milímetros, cuánto penetran brazos y piernas en el pecho o la mochila.
