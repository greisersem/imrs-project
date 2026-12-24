import numpy as np
from config import SAMPLE, B


def reference(commands, radius):
    """Exact planar integration of piecewise constant wheel commands."""
    _, left, right = commands.T
    ds = radius*(left+right)*SAMPLE/2
    da = radius*(right-left)*SAMPLE/B
    yaw = np.cumsum(da)
    delta = ds*np.sinc(da/(2*np.pi))*np.exp(1j*(yaw-da/2))
    z = np.cumsum(delta)
    return np.column_stack((np.arange(len(z))*SAMPLE, z.real, z.imag, yaw))
