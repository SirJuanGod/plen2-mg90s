# src/sim: modelo MuJoCo y reproductor

[← README principal](../../README.md)

```bash
python build_model.py              # ensambla plen2.xml a partir de las piezas de assets/
python play.py                     # lista las coreografías
python play.py 26                  # visor 3D con la 26 (Twist Dance), en bucle
python play.py 26 --video x.mp4    # video (pip install imageio imageio-ffmpeg); sin pantalla: MUJOCO_GL=egl
python play.py --check             # prueba todas y dice en cuáles se cae o golpea la mochila
```

## build_model.py

- **Posiciones:** medidas en los agujeros y pivotes de los propios STL.
- **Sentido de giro y postura inicial:** los del editor de movimientos oficial (`plen-MotionEditor_Web`).
- **Ejes del robot:** x = adelante, y = izquierda, z = arriba; las medidas en mm y gramos. Los ejes laterales están espejados entre los dos lados.
- **Piezas:** de `assets/stl-mg90s`; la cabeza y la barbilla salen de `assets/stl-oled`.
- **Ruta de las piezas:** `plen2.xml` las referencia de forma relativa (`../../assets`), así la carpeta se puede mover.

**Servo MG90S a 4.8 V:** par de 1.8 kg·cm (`TORQUE`, en N·m) y 0.10 s por 60° (`SPEED`, en rad/s). La amortiguación `TORQUE / SPEED` da la curva par-velocidad de un motor: sin carga llega a `SPEED`.

**Masas estimadas. Pesa tu robot y ajusta:**
- PLA casi macizo, `PLASTIC = 1.1e-3` g/mm³, porque las paredes son finas.
- Shield FNK0050 de 35 g, portapilas con 2 × 18650 de 109 g y Pi 5 con disipador de 70 g.

**Geometría:**
- Los ejes van en mm. El hombro lleva el servo con el eje hacia el lado y la cadera con el eje hacia abajo.
- `TIP` es la punta del pivote delantero de brazos y cadera.
- En reposo, los brazos salen 11.5° hacia fuera.
- La OLED va inclinada 13°, como la ventana de `assets/stl-oled/head.stl`; los ojos del modelo son solo una imagen de ejemplo.

**Choques:** todo choca contra el suelo, y una pierna contra la otra. No hay choque brazo-cuerpo.

## play.py

- Usa el mismo código que mueve el robot real (`src/pi/plen.py`).
- Espera 0.6 s quieto al principio y al final.
- Las coreografías `Get_Up` empiezan con el robot tumbado.
- `bump()` mide cuánto se meten brazos o piernas en el pecho o la mochila (mm), moviendo solo las articulaciones. Torso, `shoulder_pitch` y `thigh_yaw` no cuentan, porque van unidos al torso.
