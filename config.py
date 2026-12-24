"""One-factor-at-a-time study. Lengths in metres, mass in kg."""
from dataclasses import dataclass, replace
from pathlib import Path
import math

ROOT = Path(__file__).resolve().parent
XML = ROOT / 'model/robot_v2.xml'
B = .2
WHEELS = ('fl', 'fr', 'rl', 'rr')
LIMIT = .59
SAMPLE = .001
OFFSET = {'center': (0., 0.), 'front': (.010, 0.), 'left': (0., .010)}


@dataclass(frozen=True)
class Config:
    robot_kg: float
    mu: float = .8
    com: str = 'center'
    wheelbase_m: float = .18602362
    diameter_m: float = .09
    width_m: float = .03747094
    dt: float = .00025

    @property
    def radius(self):
        return self.diameter_m/2


def cases(mass):
    if not math.isfinite(mass) or .7*mass <= .6:
        raise ValueError('Масса должна превышать 0,857143 кг, чтобы после облегчения осталась масса корпуса.')
    base = Config(mass)
    studies = {
        'robot_kg': (.7*mass, .8*mass, .9*mass),
        'mu': (.4, .6, 1., 1.2),
        'com': ('front', 'left'),
        'wheelbase_m': (.120, .140, .160),
        'diameter_m': (.070, .110),
        'width_m': (.020, .030),
    }
    result = {'base': ('base', base)}
    for factor, values in studies.items():
        for value in values:
            label = value if isinstance(value,str) else f'{value:.8g}'
            result[f'{factor}_{label}'] = (factor, replace(base, **{factor:value}))
    return result
