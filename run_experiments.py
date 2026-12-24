"""One command for simulation, real log processing and reporting."""
import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import mujoco
import numpy as np

from config import ROOT, XML, SAMPLE, cases
from maneuvers import ROUTES, schedule
from simulation import COLUMNS, build, simulate
from kinematics import reference


def run(task):
    path, case, factor, cfg, routes, show = task
    directory = path / case
    directory.mkdir()
    model = build(cfg)
    info = dict(**asdict(cfg), factor=factor, sample_s=SAMPLE,
                xml_sha256=hashlib.sha256(XML.read_bytes()).hexdigest(),
                solimp=' '.join(map(str, model.geom_solimp[0])),
                chassis_kg=float(model.body('platform').mass[0]), mujoco=mujoco.__version__)
    (directory/'config.json').write_text(json.dumps(info, indent=2))
    for route in routes:
        commands = schedule(route, cfg.radius)
        ref = reference(commands, cfg.radius)
        try:
            actual = simulate(model, commands, cfg, show)
        except RuntimeError as err:
            raise RuntimeError(f'{case}/{route}: {err}') from err
        np.testing.assert_allclose(actual[:, 0], ref[:, 0])
        np.savetxt(directory/f'{route}.csv', np.column_stack((actual, ref[:,1:])),
                   delimiter=',', fmt='%.11g', comments='',
                   header=','.join(COLUMNS + ['x_ref','y_ref','yaw_ref']))
        print(case, route, len(actual), flush=True)


def main():
    parser = argparse.ArgumentParser(description='Эксперименты без груза')
    parser.add_argument('--mass', help='Измеренная масса робота с колёсами, кг')
    parser.add_argument('--case', help='Одна конфигурация, например base')
    parser.add_argument('--route', choices=ROUTES)
    parser.add_argument('--show', action='store_true')
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--analyze', type=Path)
    args = parser.parse_args()
    if args.analyze:
        path = args.analyze
    else:
        raw = args.mass or input('Полная масса робота без груза, кг: ')
        try:
            mass = float(raw.replace(',', '.'))
            matrix = cases(mass)
        except ValueError as err:
            parser.error(str(err))
        if args.case and args.case not in matrix:
            parser.error('Доступные варианты: '+', '.join(matrix))
        if args.jobs < 1:
            parser.error('--jobs > 0')
        selected = [args.case] if args.case else list(matrix)
        routes = [args.route] if args.route else list(ROUTES)
        path = args.output or ROOT/'results'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        path.mkdir(parents=True, exist_ok=False)
        plan = dict(mass_kg=mass, cases=selected, routes=routes)
        plan["settings"] = {name: dict(factor=matrix[name][0], **asdict(matrix[name][1])) for name in selected}
        (path/'plan.json').write_text(json.dumps(plan, indent=2))
        print(path, flush=True)
        tasks = [(path, case, *matrix[case], routes, args.show) for case in selected]
        if args.show or args.jobs == 1 or len(tasks) == 1:
            for task in tasks:
                run(task)
        else:
            with ProcessPoolExecutor(max_workers=args.jobs) as pool:
                list(pool.map(run, tasks))
    from plots import analyze
    analyze(path)


if __name__ == '__main__':
    main()
