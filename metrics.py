import numpy as np
from config import LIMIT, B


def rms(x):
    return np.sqrt(np.mean(x*x))


def errors(a):
    # Express both paths in the starting chassis frame.
    z = a['x'] + 1j*a['y']
    z = (z-z[0])*np.exp(-1j*a['yaw'][0])
    yaw = np.unwrap(a['yaw'])-a['yaw'][0]
    target = a['x_ref'] + 1j*a['y_ref']
    delta = yaw-a['yaw_ref']
    return z, target, abs(z-target), np.angle(np.exp(1j*delta)), delta


def metrics(a, route, cfg):
    z, target, e, angle, continuous = errors(a)
    seg = a['segment']
    ends = np.flatnonzero(np.diff(seg)>0)[1:]
    stop = ends[-1]
    result = dict(rmse_m=rms(e), final_m=e[-1], before_braking_m=e[stop],
                  yaw_deg=np.degrees(continuous[-1]+a['yaw_ref'][-1]),
                  yaw_error_deg=np.degrees(angle[-1]),
                  accumulated_error_deg=np.degrees(continuous[-1]),
                  yaw_rmse_deg=np.degrees(rms(angle)))
    radius = cfg['diameter_m']/2
    rate = radius*(a['fr']+a['rr']-a['fl']-a['rl'])/(2*B)
    enc = np.degrees(np.sum((rate[1:]+rate[:-1])*.5*np.diff(a['time'])))
    result['encoder_deg'] = enc
    result['K'] = result['yaw_deg']/enc if route != 'straight' and abs(enc)>1 else None
    result['full_contact_pct'] = 100*np.mean(a['contacts']==15)
    end = a['time'] > a['time'][-1]-.2+1e-8
    result['stop_wheel_rms'] = rms(np.array([a[w][end] for w in ('fl','fr','rl','rr')]))
    for w in ('fl', 'fr', 'rl', 'rr'):
        torque = abs(a['tau_'+w][1:])
        cmd = a['left_cmd' if w.endswith('l') else 'right_cmd']
        result['wheel_rmse_'+w] = rms(a[w]-cmd)
        result['saturation_pct_'+w] = 100*np.mean(torque >= LIMIT-1e-8)
        for axis in ('x', 'y'):
            slip = a[f'slip_{axis}_{w}']
            valid = np.isfinite(slip)
            result[f'slip_{axis}_rms_{w}'] = rms(slip[valid]) if valid.any() else np.nan
    if route == 'straight':
        result.update(lateral_max_m=max(abs(z.imag)), lateral_rms_m=rms(z.imag))
    elif route == 'turn':
        result['drift_max_m'] = max(abs(z))
    elif route == 'arc':
        points = z[(a['time'] >= 1) & (a['time'] <= a['time'][stop]-.5)]
        mat = np.column_stack((2*points.real, 2*points.imag, np.ones(len(points))))
        (x, y, c), _, rank, _ = np.linalg.lstsq(mat, abs(points)**2, rcond=None)
        radius = np.sqrt(max(0, c+x*x+y*y))
        span = np.ptp(np.unwrap(np.angle(points-complex(x,y))))
        result['fit_span_deg'] = np.degrees(span)
        if rank == 3 and span > np.radians(5):
            result.update(radius_m=radius, radius_error_pct=100*abs(radius-.5)/.5)
    elif route == 'square':
        for k, i in enumerate(ends, 1):
            result[f'end_{k}_m'] = e[i]
            result[f'end_{k}_deg'] = np.degrees(continuous[i])
    return result
