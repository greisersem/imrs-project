import mujoco as mj
import mujoco.viewer
import time
import pynput
from pathlib import Path

model_path = Path(__file__).parent / "model" / "robot_v2.xml"
model = mj.MjModel.from_xml_path(str(model_path))
data = mj.MjData(model)

def on_press(key):
    if key == pynput.keyboard.Key.up:
        data.actuator("fl_motor").ctrl[0] = 5
        data.actuator("fr_motor").ctrl[0] = 5
        data.actuator("rl_motor").ctrl[0] = 5
        data.actuator("rr_motor").ctrl[0] = 5
    elif key == pynput.keyboard.Key.down:
        data.actuator("fl_motor").ctrl[0] = -5
        data.actuator("fr_motor").ctrl[0] = -5
        data.actuator("rl_motor").ctrl[0] = -5
        data.actuator("rr_motor").ctrl[0] = -5
    elif key == pynput.keyboard.Key.left:
        data.actuator("fl_motor").ctrl[0] = -5
        data.actuator("fr_motor").ctrl[0] = 5
        data.actuator("rl_motor").ctrl[0] = -5
        data.actuator("rr_motor").ctrl[0] = 5
    elif key == pynput.keyboard.Key.right:
        data.actuator("fl_motor").ctrl[0] = 5
        data.actuator("fr_motor").ctrl[0] = -5
        data.actuator("rl_motor").ctrl[0] = 5
        data.actuator("rr_motor").ctrl[0] = -5

def on_release(key):
    data.actuator("fl_motor").ctrl[0] = 0.
    data.actuator("fr_motor").ctrl[0] = 0.
    data.actuator("rl_motor").ctrl[0] = 0.
    data.actuator("rr_motor").ctrl[0] = 0.


with mujoco.viewer.launch_passive(model, data) as viewer:
    with pynput.keyboard.Listener(on_press=on_press, on_release=on_release) as listener:
        fps = 60
        dt = model.opt.timestep
        frame = 0
        start_time = time.perf_counter()

        while viewer.is_running():
            frame += 1
            target_time = frame / fps

            while data.time + dt < target_time:
                mj.mj_step(model, data)

            viewer.sync()

            elapsed_time = time.perf_counter() - start_time
            remaining_time = target_time - elapsed_time
            if remaining_time > 0:
                time.sleep(remaining_time)
