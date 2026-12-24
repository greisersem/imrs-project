import csv
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from config import B, Config
from maneuvers import ROUTES, schedule
from kinematics import reference
from metrics import errors, metrics

TITLES = dict(straight='Прямая', turn='Разворот', arc='Дуга', square='Квадрат')
LABELS = dict(robot_kg='Масса, кг', mu='Трение', com='Центр масс',
              wheelbase_m='База, мм', diameter_m='Диаметр, мм', width_m='Ширина, мм')
plt.rcParams.update({'axes.grid': True, 'grid.alpha': .24, 'axes.spines.top': False,
                     'axes.spines.right': False, 'font.size': 9})


def details(a, route, case, path, radius):
    z, target, e, angle, _ = errors(a)
    fig, axes = plt.subplots(3, 2, figsize=(12, 9), layout='constrained')
    fig.suptitle(f'{TITLES[route]}   /   {case}', fontsize=15)
    xy, err, heading, rate, left, right = axes.flat
    xy.plot(target.real, target.imag, '--', label='Эталон')
    xy.plot(z.real, z.imag, label='Робот')
    xy.scatter(z[-1].real, z[-1].imag, color='tab:orange')
    xy.set(xlabel='X, м', ylabel='Y, м', aspect='equal', adjustable='datalim')
    xy.legend()
    t = a['time']
    err.plot(t, e)
    err.set_ylabel('Ошибка положения, м')
    heading.plot(t, np.degrees(angle))
    heading.set_ylabel('Ошибка курса, °')
    rate.plot(t, radius*(a['right_cmd']-a['left_cmd'])/B, '--', label='Задание')
    rate.plot(t, radius*(a['fr']+a['rr']-a['fl']-a['rl'])/(2*B), label='Энкодеры')
    rate.plot(t, a['wz'], label='Корпус')
    rate.set_ylabel('Угловая скорость, рад/с')
    rate.legend()
    for ax, side, w in [(left, 'left', 'l'), (right, 'right', 'r')]:
        ax.plot(t, a[side+'_cmd'], '--', label='Задание')
        for prefix in 'fr':
            ax.plot(t, a[prefix+w], label=(prefix+w).upper())
        ax.set_ylabel('Скорость колёс, рад/с')
        ax.legend()
    for ax in list(axes.flat)[1:]:
        ax.set_xlabel('Время, с')
    fig.savefig(path/f'{route}.png', dpi=115)
    plt.close(fig)


def table(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def sensitivity(p, p0, y, y0):
    """Signed secant elasticity relative to the baseline."""
    if p == p0 or not p0 or not y0 or not np.isfinite(y+y0):
        return None
    return ((y-y0)/y0)/((p-p0)/p0)


def factors(rows, path):
    specs = [('straight','final_m',1000,'Прямая · ошибка, мм'),
             ('turn','yaw_deg',1,'Разворот · угол, °'),
             ('turn','final_m',1000,'Смещение центра, мм'),
             ('arc','radius_m',1,'Дуга · радиус, м'),
             ('square','final_m',1,'Квадрат · ошибка, м'),
             ('turn','K',1,'Разворот · K')]
    fig, axes = plt.subplots(len(specs),len(LABELS), figsize=(17,14),
                             sharey='row', layout='constrained')
    fig.suptitle('Влияние факторов на движение   •   оранжевая точка — базовый вариант', fontsize=15)
    ranges, normalized = [], []
    for i, (route, key, scale, title) in enumerate(specs):
        for j, (field,label) in enumerate(LABELS.items()):
            ax = axes[i,j]
            subset = [r for r in rows if r['route']==route and r['factor'] in ('base',field)]
            subset.sort(key=lambda r:r[field])
            y = np.array([r.get(key) if r.get(key) is not None else np.nan for r in subset])*scale
            idx = next(k for k,r in enumerate(subset) if r['case']=='base')
            for k, r in enumerate(subset):
                if k == idx:
                    continue
                # A nominally stationary centre has near-zero displacement.
                eligible = field != 'com' and not (route == 'turn' and key == 'final_m')
                value = sensitivity(r[field],subset[idx][field],y[k],y[idx]) if eligible else None
                normalized.append(dict(case=r['case'],factor=field,metric=title,
                                       p0=subset[idx][field],p=r[field],y0=y[idx],y=y[k],
                                       delta=y[k]-y[idx],S=value,
                                       contact_pct=r['full_contact_pct']))
            if field == 'com':
                x = np.arange(3)
                labels = [dict(center='Центр',front='Вперёд',left='Влево')[r[field]] for r in subset]
            else:
                x = [r[field]*(1000 if field.endswith('_m') else 1) for r in subset]
                labels = [f'{v:.4g}' for v in x]
            ax.plot(x,y,'o' if field=='com' else 'o-',color='#206283')
            ax.scatter(x[idx],y[idx],s=60,color='#e77b25',zorder=3)
            ax.set_xticks(x,labels,fontsize=8)
            ax.margins(.18)
            ax.ticklabel_format(axis='y', useOffset=False)
            if not i:
                ax.set_title(label)
            if not j:
                ax.set_ylabel(title)
            ranges.append(dict(metric=title,factor=field,baseline=y[idx],
                               span=np.ptp(y),max_change=max(abs(y-y[idx])) if np.isfinite(y).all() else np.nan))
    fig.savefig(path/'factors.png',dpi=120)
    plt.close(fig)
    table(path/'sensitivity.csv',ranges)
    table(path/'normalized.csv',normalized)
    return ranges, normalized


def analyze(path):
    plan = json.loads((path/'plan.json').read_text())
    rows = []
    for case in plan['cases']:
        directory = path/case
        cfg = json.loads((directory/'config.json').read_text())
        if 'settings' in plan:
            saved = dict(plan['settings'][case])
            factor = saved.pop('factor')
            c = Config(**saved)
        else:
            # Older archives contain the configuration only in each config.json.
            factor = cfg['factor']
            c = Config(**{k:cfg[k] for k in Config.__dataclass_fields__})
        if cfg['factor']!=factor or any(cfg[k]!=v for k,v in vars(c).items()):
            raise ValueError(f'Настройки расходятся с планом: {case}')
        for route in plan['routes']:
            file = directory/f'{route}.csv'
            data = np.loadtxt(file, delimiter=',', skiprows=1)
            with file.open() as stream:
                columns = stream.readline().strip().split(',')
            a = dict(zip(columns, data.T))
            commands = schedule(route,c.radius)
            np.testing.assert_allclose(data[:,[16,1,2]],commands,atol=1e-9)
            np.testing.assert_allclose(data[:,[0,-3,-2,-1]],reference(commands,c.radius),atol=1e-8)
            if not np.isfinite(data[:,:21]).all():
                raise ValueError(file)
            rows.append(dict(case=case, route=route, **cfg, **metrics(a, route, cfg)))
            details(a, route, case, directory, c.radius)
    table(path/'summary.csv',rows)
    lines = ['# Результаты моделирования', '',
             f"Масса без груза {plan['mass_kg']:g} кг. Завершено заездов — {len(rows)}.",'',
             '| Манёвр | Ошибка финиша, мм | Курс корпуса, ° | Курс по энкодерам, ° | K |',
             '|---|---:|---:|---:|---:|']
    for r in rows:
        if r['case'] == 'base' or len(plan['cases'])==1:
            k = f"{r['K']:.3f}" if r['K'] is not None else '—'
            lines.append(f"| [{TITLES[r['route']]}]({r['case']}/{r['route']}.png) | "
                         f"{1000*r['final_m']:.2f} | {r['yaw_deg']:.2f} | {r['encoder_deg']:.2f} | {k} |")
    lines += ['', 'K — отношение поворота корпуса к оценке по энкодерам.',
              'Цели по курсу для прямой, разворота, дуги и квадрата равны 0°, 180°, 90° и 360°.', '']
    if len(rows)==len(plan['cases'])*len(ROUTES) and 'base' in plan['cases'] and len(plan['cases'])>1:
        ranges, normalized = factors(rows,path)
        lines += ['## Чувствительность в выбранных диапазонах','',
                  'Размах — разница максимума и минимума по всем проверенным уровням фактора.',
                  '', '| Показатель | Размах при смене трения | Наибольший размах при изменении конструкции |',
                  '|---|---:|---|']
        for title in dict.fromkeys(r['metric'] for r in ranges):
            values = {r['factor']:r['span'] for r in ranges if r['metric']==title}
            mu = values.pop('mu')
            best = max(values,key=values.get)
            if np.isfinite([mu,*values.values()]).all():
                lines.append(f'| {title} | {mu:.4g} | {LABELS[best]} ({values[best]:.4g}) |')
            else:
                lines.append(f'| {title} | — | Недостаточно данных |')
        lines += ['', '![Сравнение факторов](factors.png)', '',
                  '## Нормированная чувствительность', '',
                  'S = ((Y − Y₀) / Y₀) / ((P − P₀) / P₀). Это оценка на интервале от базы до варианта. '
                  'Отрицательный знак указывает на изменение показателя в обратную сторону. '
                  'При смещении центра масс и для почти нулевого дрейфа нормировка не применяется.',
                  '', '| Фактор | Уровень | Изменение P | S угла разворота | Изменение угла |',
                  '|---|---:|---:|---:|---:|']
        for n in normalized:
            if n['metric'] == 'Разворот · угол, °' and n['S'] is not None:
                field = n['factor']
                level = n['p']*(1000 if field.endswith('_m') else 1)
                lines.append(f"| {LABELS[field]} | {level:g} | {n['p']/n['p0']-1:+.1%} | "
                             f"{n['S']:+.3f} | {n['delta']:+.2f}° |")
        lines += ['', '[Все оценки](normalized.csv) · [Размахи](sensitivity.csv) · [Сводка](summary.csv)', '',
                  'Сравнение относится к выбранным диапазонам. Трение задаётся для пары колесо–пол. '
                  'Укороченные базы являются расчётными вариантами, монтажные зазоры не гарантированы.', '']
    lines += ['## Контроль качества', '',
              'Для проверки выделены заезды с одновременным контактом всех колёс менее 90% времени '
              'или RMS скорости колёс за последние 0,2 с выше 0,05 рад/с. Пороги диагностические.','']
    flagged = [r for r in rows if r['full_contact_pct']<90 or r['stop_wheel_rms']>.05]
    for r in flagged:
        lines.append(f"- {r['case']} / {r['route']} — контакт {r['full_contact_pct']:.1f}%, "
                     f"RMS {r['stop_wheel_rms']:.3g} рад/с")
    if not flagged:
        lines.append('Заездов с этими признаками нет.')
    (path/'report.md').write_text('\n'.join(lines)+'\n')
    print(f'Проверено заездов: {len(rows)}. Отчёт: {path}/report.md')
