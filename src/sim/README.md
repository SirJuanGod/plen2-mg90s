# :video_game: src/sim: modelo MuJoCo

[:arrow_left: Volver al README principal](../../README.md)

```mermaid
flowchart LR
    STL["assets/stl*<br/>piezas y modelo.json"] --> B["build_model.py"]
    B --> X["plen2.xml"]
    X --> P["play.py<br/>visor, video y revisión"]
    X --> E["ML/env.py<br/>entrenamiento"]
    M["src/motions"] --> P
    M --> E
```

```bash
python build_model.py              # genera plen2.xml
python play.py                     # lista las coreografías
python play.py 26                  # visor 3D con la coreografía 26, en bucle
python play.py 26 --video x.mp4    # video; sin pantalla: MUJOCO_GL=egl
python play.py --check             # detecta caídas y choques con la mochila en todas las coreografías
```

## :triangular_ruler: Convenciones

| Elemento | Convención |
|---|---|
| Ejes del robot | x hacia adelante, y hacia la izquierda, z hacia arriba |
| Unidades | milímetros y gramos en las piezas; SI en MuJoCo |
| Sentido de giro y postura inicial | Los del editor de movimientos oficial de PLEN2 |
| Posiciones de las articulaciones | Medidas en los agujeros y pivotes de los propios STL |
| Rutas de las piezas | Relativas (`../../assets`), lo que permite mover la carpeta |

## :straight_ruler: Medidas del modelo

Las medidas que el simulador necesita y que un STL no contiene se guardan junto a las piezas, en archivos de datos:

| Archivo | Contenido |
|---|---|
| `assets/stl-mg90s/modelo.json` | Ensanchamiento de cada pieza respecto a la original (`STRETCH`), posición y orientación de cada servo (`SERVOS`), dimensiones del MG90S |
| `assets/stl-mochila/modelo.json` | Altura del torso, piezas de la mochila, volumen de batería, shield y Pi (`STACK`), posición y ejes del IMU |

Las masas de las piezas impresas se calculan a partir del volumen de cada STL. Al modificar una pieza, su STL y su `modelo.json` deben exportarse juntos desde el mismo modelo CAD.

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
> Las masas son estimaciones. Para mejorar la fidelidad de la simulación, conviene pesar el robot ensamblado y ajustar estos valores en `build_model.py`.

## :boom: Choques

Todas las piezas chocan con el suelo y una pierna con la otra; no se modelan choques entre brazos y cuerpo. `play.py --check` mide por separado, en milímetros, cuánto penetran brazos y piernas en el pecho o la mochila.
