import glob, os, re
import numpy as np, pandas as pd
RES = os.environ.get('SCAPO_RESULTS', 'log/results')
SYN = ['laptop_h', 'safe', 'eyeglasses', 'oven', 'washing_machine']
REAL = ['basket_output', 'drawer_output', 'laptop_output', 'scissor_output', 'suitcase_output']
SEEDS = {'basket_output': 3, 'drawer_output': 2, 'laptop_output': 3, 'scissor_output': 3, 'suitcase_output': 2}
num = lambda s: [float(x) for x in re.findall(r'[-\d.]+', s)]


def syn(f):
    blk = None
    if not os.path.exists(f): return None
    for line in open(f, errors='ignore'):
        if line.startswith('--- '): blk = line
        m = re.search(r'mean_seg:tensor\(\[([^]]*)\]\)-mean_joint:tensor\(\[([^]]*)\]\)-mean_drct:tensor\(\[([^]]*)\]\)-mean_trans:tensor\(\[([^]]*)\]\)-mean_rotation:tensor\(\[([^]]*)\]\)', line)
        if m and blk and ('epoch 200' in blk):
            S, C, Dd, t, R = [sum(num(g)) / len(num(g)) for g in m.groups()]
            return [S * 100, Dd, C, R, t]
    return None


def summ(f):
    d = pd.read_csv(f).apply(pd.to_numeric, errors='coerce')
    g = lambda p: d[[c for c in d.columns if c.startswith(p + '_') and c[len(p) + 1:].isdigit()]].values.mean(1)
    seg, J, Dr, R, T = g('seg'), g('joint'), g('direction'), g('rotation'), g('translation')
    ok = ~np.isnan(seg); o = [(seg[ok] > .75).mean() * 100, (seg[ok] > .5).mean() * 100]
    o += [((Dr[ok] < a) & (J[ok] < c)).mean() * 100 for a, c in [(5, .5), (10, 1.), (15, 1.5)]]
    o += [((R[ok] < a) & (T[ok] < c)).mean() * 100 for a, c in [(5, .5), (10, 1.), (15, 1.5)]]
    return o


def real(c, tag):
    fs = sorted(glob.glob(f'log/{c}_x_{tag}_test/model_*/csv/*_eval.csv'))
    return summ(fs[-1]) if fs else None


def mean(vs):
    vs = [v for v in vs if v]
    return ([sum(v[i] for v in vs) / len(vs) for i in range(len(vs[0]))], len(vs)) if vs else (None, 0)


def table(name, cats, cols, ours, prec):
    print(f'\n{name:18s}' + ''.join(f'{k:>9s}' for k in cols))
    for c in cats:
        v, n = ours[c]
        print(f'  {c:16s}' + (''.join(f'{x:9.{prec(k)}f}' for x, k in zip(v, cols)) + f'   (mean of {n} seeds)' if v else '   (missing)'))
    vs = [ours[c][0] for c in cats if ours[c][0]]
    if len(vs) == len(cats):
        print(f'  {"mean":16s}' + ''.join(f'{sum(v[i] for v in vs) / len(vs):9.{prec(k)}f}' for i, k in enumerate(cols)))


ours = {c: mean([syn(f'{RES}/x_{c}_{T}_fvbr.result') for T in ('st', 'sts2', 'sts3')]) for c in SYN}
table('Synthetic', SYN, ['S', 'D', 'C', 'R', 't'], ours, lambda k: 3 if k in 'Ct' else 2)
ours = {c: mean([real(c, T + '_fvbr') for T in ['sj', 'sjs2', 'sjs3'][:SEEDS[c]]]) for c in REAL}
table('Real world', REAL, ['IoU75', 'IoU50', 'J5', 'J10', 'J15', 'P5', 'P10', 'P15'], ours, lambda k: 2)
