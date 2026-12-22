import csv
import math
import time
from pathlib import Path

import mujoco as mj
import mujoco.viewer

folder = Path(__file__).parent
model = mj.MjModel.from_xml_path(str(folder / "model" / "robot_v2.xml"))
data = mj.MjData(model)
dt = model.opt.timestep

wheel_radius = 0.045  # м
track = 0.2  # расстояние между бортами, м
speed = 0.2  # м/с
distance = 1.0  # м


def drive(v, omega, duration):
    # Переводим скорость корпуса в угловые скорости колёс, рад/с.
    left = (v - omega * track / 2) / wheel_radius
    right = (v + omega * track / 2) / wheel_radius
    data.ctrl[:] = left, right, left, right  # FL, FR, RL, RR

    for step in range(round(duration / dt)):
        if not viewer.is_running():
            return

        mj.mj_step(model, data)
        mj.mj_forward(model, data)  # обновляем датчики после шага
        t = data.time - start_time
        save_data(t)

        # Обновляем окно примерно 60 раз в секунду.
        if step % 17 == 0:
            viewer.sync()
            time.sleep(max(0, t - (time.perf_counter() - start_clock)))


def save_data(t):
    x, y, _ = data.sensor("robot_pos").data
    rotation = data.body("platform").xmat
    yaw = math.atan2(rotation[3], rotation[0])
    fl = data.sensor("fl_enc").data[0]
    fr = data.sensor("fr_enc").data[0]
    rl = data.sensor("rl_enc").data[0]
    rr = data.sensor("rr_enc").data[0]

    # Скорости корпуса нужны для расчёта скольжения колёс.
    velocity = data.sensor("robot_linvel").data
    angular = data.sensor("robot_angvel").data
    writer.writerow([t, data.ctrl[0], data.ctrl[1], fl, fr, rl, rr,
                     x, y, yaw, *velocity, *angular])


# Даём роботу полсекунды на установление контакта с полом.
mj.mj_step(model, data, nstep=round(0.5 / dt))
mj.mj_forward(model, data)
start_time = data.time

(folder / "results").mkdir(exist_ok=True)
with mujoco.viewer.launch_passive(model, data) as viewer:
    viewer.cam.distance = 2.0
    viewer.cam.elevation = -80
    with open(folder / "results" / "straight.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["time", "left_cmd", "right_cmd", "fl", "fr", "rl", "rr",
                         "x", "y", "yaw", "vx", "vy", "vz", "wx", "wy", "wz"])
        save_data(0)
        start_clock = time.perf_counter()

        drive(speed, 0, distance / speed)
        drive(0, 0, 1.0)  # одинаковое время для торможения
