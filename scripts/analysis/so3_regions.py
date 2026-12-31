"""How different are the labor markets of the Colombian regions? Pre-shock data (2007-2012) only.
Signed trends by region and their relation with exposure are not printed: they are the placebo evidence of the design.
Regions: the five of the DANE household survey. Usage: python -I so3_regions.py <pre.csv>"""
import sys, numpy as np, pandas as pd
REG = {'Caribbean': ['BARRANQUILLA', 'CARTAGENA', 'SANTA MARTA', 'MONTERIA', 'SINCELEJO', 'VALLEDUPAR', 'RIOHACHA'],
       'Eastern': ['BUCARAMANGA', 'CUCUTA', 'TUNJA', 'VILLAVICENCIO'], 'Central': ['MEDELLIN', 'MANIZALES', 'PEREIRA', 'ARMENIA', 'IBAGUE', 'NEIVA', 'FLORENCIA'],
       'Pacific': ['CALI', 'POPAYAN', 'PASTO', 'QUIBDO'], 'Bogota': ['BOGOTA']}
Q = ['ENE-MAR', 'ABR-JUN', 'JUL-SEP', 'OCT-DIC']
def load(path):
    p = pd.read_csv(path); p['city'] = p.city.str.replace(' D.C.', '', regex=False); p = p[p.q.isin(Q)]; assert p.y.max() <= 2012
    p['t'] = (p.y - 2007) * 4 + p.q.map(Q.index); c = [x for r in REG.values() for x in r]; a = p.pivot_table(index='t', columns=['k', 'city'], values='v')
    miss = [x for x in c if x not in a['TO']]; assert not miss, miss
    return a['TO'][c].values, a['TGP'][c].values, c, np.array([r for r, v in REG.items() for _ in v])
def margins(e, p, h): return -50 * (1 / p[h:] + 1 / p[:-h]) * (e[h:] - e[:-h]), -50 * (e[h:] + e[:-h]) * (1 / p[h:] - 1 / p[:-h])
if __name__ == '__main__':
    e, p, c, g = load(sys.argv[1]); u = 100 * (1 - e / p); me, mp = margins(e, p, 4); d = me + mp; T, n = d.shape; rng = np.random.default_rng(1)
    print('region | cities | unemployment 2012 | SD of yearly change | employment margin larger | margins offset | seasonal range')
    sea = np.array([u[q::4].mean(0) for q in range(4)])
    for r in REG:
        k = g == r; print(f'{r:10s} {k.sum()} {u[-4:, k].mean():5.1f} {np.sqrt((d[:, k] ** 2).mean() - (d[:, k].mean(0) ** 2).mean()):5.2f} {(abs(me) > abs(mp))[:, k].mean():.2f} {(me * mp < 0)[:, k].mean():.2f} {np.ptp(sea[:, k], axis=0).mean():.2f}')
    def shares(x, lab):
        x = x - x.mean(0); tot = (x ** 2).sum(); co = x.mean(1, keepdims=True); y = x - co; reg = np.zeros_like(y)
        for r in np.unique(lab): reg[:, lab == r] = y[:, lab == r].mean(1, keepdims=True)
        return n * (co ** 2).sum() / tot, (reg ** 2).sum() / tot, ((y - reg) ** 2).sum() / tot
    for name, x in (('unemployment', d), ('employment margin', me), ('participation margin', mp)):
        s = shares(x, g); null = np.array([shares(x, rng.permutation(g))[1] for _ in range(2000)])
        print(f'{name:21s} common {s[0]:.2f} region {s[1]:.2f} city {s[2]:.2f} | region for random groups {null.mean():.2f}, probability {(1 + (null >= s[1]).sum()) / 2001:.3f}')
    def spread(stat):
        f = lambda lab: np.var([stat[lab == r].mean() for r in REG if r != 'Bogota']); o = f(g); return (1 + sum(f(rng.permutation(g)) >= o for _ in range(4000))) / 4001
    lv = np.sqrt((d - d.mean(0)).var(0)); print('city range: SD of yearly change', lv.min().round(2), np.median(lv).round(2), lv.max().round(2), [c[i] for i in np.argsort(-lv)[:4]], '| Cucuta', lv[c.index('CUCUTA')].round(2), 'rank', int((lv > lv[c.index('CUCUTA')]).sum()) + 1)
    print('do regions differ? probability by reassignment of cities: volatility', round(spread(lv), 3), '| employment margin larger', round(spread((abs(me) > abs(mp)).mean(0)), 3), '| offset', round(spread((me * mp < 0).mean(0)), 3), '| level', round(spread(u.mean(0)), 3), '| seasonal range', round(spread(np.ptp(sea, axis=0)), 3))
    z = d - d.mean(0); z = z - z.mean(1, keepdims=True); R = np.corrcoef(z.T); same = g[:, None] == g[None]; o = ~np.eye(n, dtype=bool); print('mean correlation of city changes, after the common part: same region', R[same & o].mean().round(3), 'other regions', R[~same].mean().round(3))
    for h in (4, 8, 12):
        x = u[h:] - u[:-h]; y = x - x.mean(1, keepdims=True); f = lambda lab: sum((y[:, lab == r].mean(1) ** 2).sum() * (lab == r).sum() for r in REG) / (y ** 2).sum()
        s = f(g); null = np.array([f(rng.permutation(g)) for _ in range(2000)]); print(f'{h // 4}-year changes: region share of what is not common {s:.2f}, random groups {null.mean():.2f}, probability {(1 + (null >= s).sum()) / 2001:.3f}')
    a, b = [np.sqrt((x - x.mean(0)).var(0)) for x in (d[:10], d[10:])]; m = abs(me) > abs(mp)
    print('do city differences last? correlation between halves: volatility', np.corrcoef(a, b)[0, 1].round(2), '| employment margin larger', np.corrcoef(m[:10].mean(0), m[10:].mean(0))[0, 1].round(2))
    # the offset by size of the movement (sampling error matters less in large ones) and by horizon
    for h in (4, 12):
        a, b = margins(e, p, h); size = np.abs(a) + np.abs(b); cut = np.quantile(size, [.5, .75])
        print(f'{h // 4}-year changes: margins offset, all {(a * b < 0).mean():.2f}, larger half {(a * b < 0)[size > cut[0]].mean():.2f}, largest quarter {(a * b < 0)[size > cut[1]].mean():.2f}')
    for s in (0.5, 1.0, 1.5):  # no real change at all, only survey error in the two shares of the working-age population
        ne = rng.normal(size=(20000,)) * s; nu = rng.normal(size=(20000,)) * s * .6  # employed; unemployed
        a, b = margins(np.array([np.full(20000, 55.), 55 + ne]), np.array([np.full(20000, 63.), 63 + ne + nu]), 1); print(f'only survey error of {s} points: offset {(a * b < 0).mean():.2f}')
