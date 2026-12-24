import numpy as np
from config import B, SAMPLE

LINE = (.2, 0, 5)
CORNER = (0, .6, np.pi/2/.6)
ROUTES = {
    'straight': [LINE],
    'turn': [(0, .6, np.pi/.6)],
    'arc': [(.1, .2, np.pi/.4)],
    'square': [LINE, CORNER] * 4,
}


def schedule(name, radius):
    """Row i applies over (t[i-1], t[i]]. Row zero is the initial state."""
    blocks = [np.zeros((1, 3))]
    for i, (v, w, duration) in enumerate(ROUTES[name] + [(0, 0, 1)], 1):
        # Quantize once at the nominal step to compare identical durations.
        n = round(duration / SAMPLE)
        blocks.append(np.tile([i, (v-w*B/2)/radius, (v+w*B/2)/radius], (n,1)))
    return np.vstack(blocks)
