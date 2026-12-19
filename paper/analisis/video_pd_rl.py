"""Video lado a lado: el mismo robot defectuoso con el PD optimizado (izquierda) y con la red residual (derecha).

    MUJOCO_GL=egl python paper/analisis/video_pd_rl.py 12 18 28 2A 2D

Usa los mismos 32 robots aleatorios que la evaluacion (semilla 123) y elige, para cada coreografia, el primero
que se cae con el PD y termina de pie con la red. Guarda assets/video/pd_vs_rl.mp4.
"""
import sys
from pathlib import Path

import imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ML"))
from env import RANDOM, Env, plen  # noqa: E402
from evaluate import PD_FILE, pd, pi  # noqa: E402

ROBOTS, SEED, SIZE = 32, 123, (480, 400)


def rollout(controller, slot):
    """Igual que evaluate.run con una coreografia: modelo, qpos de cada paso, quien acabo de pie y paso de la caida."""
    env = Env(ROBOTS, [slot], seed=SEED, realism=RANDOM, random_start=False, warp=False)
    env.reset(np.arange(ROBOTS), slots=np.zeros(ROBOTS, int))
    alive, frames, fall = np.ones(ROBOTS, bool), [], np.full(ROBOTS, 10 ** 9)
    for t in range(env.length[0] - 1):
        _, fell, _ = env.step(controller(env.observe()))
        fall[alive & fell] = t
        alive &= ~fell
        frames.append(env.qpos.copy())
    return env.model, np.array(frames), alive, fall


def label(img, lines):
    im = Image.fromarray(img)
    draw = ImageDraw.Draw(im)
    for i, (text, color) in enumerate(lines):
        draw.text((12, 10 + 26 * i), text, fill=color, font=ImageFont.load_default(20))
    return np.asarray(im)


def main(slots):
    pd_ctrl, net = pd(np.load(PD_FILE)), pi.Network(ROOT / "src" / "pi" / "policy.npz")
    names = {k: p.stem for k, p in plen.motions().items()}
    out = imageio.get_writer(ROOT / "assets" / "video" / "pd_vs_rl.mp4", fps=25, quality=7, macro_block_size=4)
    for slot in slots:
        model, q_pd, ok_pd, fall = rollout(pd_ctrl, slot)
        _, q_rl, ok_rl, _ = rollout(net, slot)
        pick = np.flatnonzero(~ok_pd & ok_rl)
        print(f"{names[slot]}: PD {ok_pd.mean():.0%} de pie, red {ok_rl.mean():.0%}; robots que solo salva la red: {len(pick)}")
        if not len(pick):
            continue
        i = pick[0]
        data, cam = mujoco.MjData(model), mujoco.MjvCamera()
        cam.type, cam.trackbodyid = mujoco.mjtCamera.mjCAMERA_TRACKING, model.body("torso").id
        cam.distance, cam.azimuth, cam.elevation = 0.55, 205, -12
        with mujoco.Renderer(model, SIZE[1], SIZE[0]) as renderer:
            def view(qpos):
                data.qpos[:] = qpos
                mujoco.mj_forward(model, data)
                renderer.update_scene(data, cam)
                return renderer.render()
            steps = list(range(0, len(q_pd), 2)) + [len(q_pd) - 1] * 25      # 50 Hz -> 25 fps, y 1 s quieto al final
            # shortcut: en este entorno solo chocan las suelas, asi que un robot caido atraviesa el suelo;
            # el lado del PD se congela en el ultimo instante (hasta la caida) con el torso a mas de 6 cm del suelo
            above = np.flatnonzero(q_pd[: min(fall[i] + 10, len(q_pd)), i, 2] > 0.06)
            stop = above[-1] if len(above) else 0
            for t in steps:
                fallen = t > stop
                left = label(view(q_pd[min(t, stop), i]), [
                    (names[slot], "black"),
                    (f"PD optimizado: se cayo a los {fall[i] * pi.DT:.1f} s" if fallen else "PD optimizado", "firebrick")])
                right = label(view(q_rl[t, i]), [(f"robot {i} de {ROBOTS}", "black"),
                                                  ("Red residual (RL): de pie", "darkgreen")])
                out.append_data(np.hstack([left, np.full((SIZE[1], 4, 3), 255, np.uint8), right]))
    out.close()
    print("guardado", ROOT / "assets" / "video" / "pd_vs_rl.mp4")


if __name__ == "__main__":
    main([s.upper() for s in sys.argv[1:]] or ["12", "18", "28", "2A", "2D"])
