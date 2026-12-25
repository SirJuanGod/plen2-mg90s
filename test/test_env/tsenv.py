from pathlib import Path
import time
import mujoco
import mujoco.viewer

MODEL_PATH = Path(__file__).resolve().parents[2] / "robot" / "plen2.xml"

model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
data = mujoco.MjData(model)

with mujoco.viewer.launch_passive(model, data) as viewer:
    viewer.opt.frame = mujoco.mjtFrame.mjFRAME_SITE

    last_print = 0.0
    while viewer.is_running():
        step_start = time.time()

        mujoco.mj_step(model, data)
        viewer.sync()

        if data.time - last_print >= 0.5:
            gyro = data.sensor("gyro").data
            accel = data.sensor("accel").data
            print(f"t={data.time:.2f}s | Gyro: {gyro.round(3)} | Accel: {accel.round(3)}")
            last_print = data.time

        elapsed = time.time() - step_start
        if elapsed < model.opt.timestep:
            time.sleep(model.opt.timestep - elapsed)