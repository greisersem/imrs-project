import time
import xml.etree.ElementTree as ET
from contextlib import nullcontext

import mujoco as mj
import numpy as np

from config import XML, OFFSET, WHEELS, LIMIT, SAMPLE, B

COLUMNS = ('time left_cmd right_cmd fl fr rl rr x y yaw vx vy vz wx wy wz segment '
           'tau_fl tau_fr tau_rl tau_rr slip_x_fl slip_x_fr slip_x_rl slip_x_rr '
           'slip_y_fl slip_y_fr slip_y_rl slip_y_rr contacts').split()


def build(cfg):
    tree = ET.parse(XML).getroot()
    for mesh in tree.findall('asset/mesh'):
        path = (XML.parent / mesh.get('file')).resolve()
        mesh.set('file', str(path))
    tree.find('option').set('timestep', str(cfg.dt))
    tree.find('default/geom').set('friction', f'{cfg.mu} .005 .0001')
    wheel = tree.find("default/default[@class='wheel']/geom")
    chassis = cfg.robot_kg - 4*float(wheel.get('mass'))
    if cfg.wheelbase_m <= cfg.diameter_m:
        raise ValueError("Недостаточно места между колёсами одного борта")
    if chassis <= 0:
        raise ValueError('Invalid chassis mass')
    platform = tree.find("worldbody/body[@name='platform']")
    platform.find('geom').set('mass', str(chassis))
    platform.set('pos', f'0 0 {cfg.radius+.025}')
    wheel.set('size', f'{cfg.radius} {cfg.width_m/2}')
    scale = cfg.diameter_m/.09
    tree.find("asset/mesh[@name='tire']").set('scale', f'{scale} {scale} {cfg.width_m/.03747094}')
    for name in WHEELS:
        body = platform.find(f"body[@name='{name}_wheel']")
        x = cfg.wheelbase_m/2 if name.startswith('f') else -cfg.wheelbase_m/2
        y = B/2 if name.endswith('l') else -B/2
        body.set('pos', f'{x} {y} -.025')
        offset = -np.sign(y)*cfg.width_m/2
        body.find("geom[@class='visual_wheel']").set('pos', f'0 {offset} 0')
    m = mj.MjModel.from_xml_string(ET.tostring(tree, encoding='unicode'))
    # Shift the chassis inertial frame, keeping its central inertia and mass fixed.
    # Symmetric wheels contribute zero XY first moment.
    m.body('platform').ipos[:2] = np.array(OFFSET[cfg.com])*cfg.robot_kg/chassis
    d = mj.MjData(m)
    mj.mj_setConst(m,d)
    mj.mj_forward(m,d)
    np.testing.assert_allclose(d.subtree_com[m.body('platform').id,:2], OFFSET[cfg.com], atol=1e-10)
    np.testing.assert_allclose(m.body_mass.sum(), cfg.robot_kg)
    np.testing.assert_allclose(m.actuator_gear[:, 0], 1)
    np.testing.assert_allclose(m.actuator_forcerange[:, 1], LIMIT)
    for i, name in enumerate(WHEELS):
        body = m.body(name+'_wheel')
        assert m.actuator(i).name == name+'_motor'
        np.testing.assert_allclose(abs(body.pos[:2]), [cfg.wheelbase_m/2, B/2])
        np.testing.assert_allclose(m.geom_size[body.geomadr[0], :2], [cfg.radius,cfg.width_m/2])
    return m


def simulate(m, commands, cfg, show=False):
    if (commands[:, 1:].max() > m.actuator_ctrlrange[:, 1].min() or
            commands[:, 1:].min() < m.actuator_ctrlrange[:, 0].max()):
        raise ValueError('Wheel command exceeds ctrlrange')
    d = mj.MjData(m)
    mj.mj_step(m, d, nstep=round(.5/cfg.dt))
    mj.mj_forward(m, d)
    substeps = round(SAMPLE/cfg.dt)
    np.testing.assert_allclose(substeps*cfg.dt, SAMPLE)
    start = d.time
    platform = d.body('platform')
    ids = [m.body(w+'_wheel').id for w in WHEELS]
    # World-frame twist at each wheel centre and contact lever arms.
    twist = np.empty((len(commands), 4, 6))
    arms = np.zeros((len(commands), 4, 3))
    touching = np.zeros((len(commands), 4), dtype=bool)
    rows = np.zeros((len(commands), len(COLUMNS)))
    context = nullcontext()
    if show:
        import mujoco.viewer as viewer
        context = viewer.launch_passive(m, d)
    with context as win:
        if show:
            win.cam.distance = 4
            win.cam.elevation = -80
        clock = time.perf_counter()
        for i, (segment, left, right) in enumerate(commands):
            if i:
                d.ctrl[:] = left, right, left, right
                mj.mj_step(m, d, nstep=substeps)
                rows[i, 17:21] = d.actuator_force
                mj.mj_forward(m, d)
            row = rows[i]
            row[:3] = i*SAMPLE, left, right
            row[3:9] = d.sensordata[:6]
            row[9] = np.arctan2(platform.xmat[3], platform.xmat[0])
            row[10:16] = d.sensordata[7:13]
            row[16] = segment
            for j, bid in enumerate(ids):
                mj.mj_objectVelocity(m, d, mj.mjtObj.mjOBJ_BODY, bid, twist[i,j], 0)
            contacts = d.contact
            if d.ncon:
                bodies = m.geom_bodyid[contacts.geom]
                if np.any(bodies.min(axis=1) != 0) or not np.all(np.isin(bodies.max(axis=1), ids)):
                    raise RuntimeError('Unexpected non-wheel contact')
                if np.any(abs(contacts.friction[:,0]-cfg.mu)>1e-8):
                    raise RuntimeError('Unexpected contact friction')
                for j, bid in enumerate(ids):
                    mask = bodies.max(axis=1) == bid
                    if mask.any():
                        touching[i,j] = True
                        arms[i,j] = contacts.pos[mask].mean(axis=0) - d.xipos[bid]
            if show and i % max(1, round(1/60/SAMPLE)) == 0:
                if not win.is_running():
                    raise InterruptedError('Viewer closed before finish')
                win.sync()
                time.sleep(max(0, clock + row[0] - time.perf_counter()))
    if d.warning.number.any() or abs(d.time-start-rows[-1,0]) > 1e-7:
        raise RuntimeError(f'Incomplete/unstable run: {d.warning.number}')
    velocity = twist[:,:,3:] + np.cross(twist[:,:,:3], arms)
    s, c = np.sin(rows[:,9,None]), np.cos(rows[:,9,None])
    vx, vy = velocity[:,:,0], velocity[:,:,1]
    rows[:,21:25] = c*vx+s*vy
    rows[:,25:29] = c*vy-s*vx
    rows[:,29] = touching @ np.array([1,2,4,8])
    if not np.isfinite(rows).all() or not touching.any():
        raise RuntimeError('Invalid simulation data')
    rows[:,21:29][~np.tile(touching, (1,2))] = np.nan
    return rows
