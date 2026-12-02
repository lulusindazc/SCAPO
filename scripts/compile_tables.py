"""Results tables: SCAPO paper numbers vs these runs (mean over the seed repeats of run_synthetic.sh / run_real.sh).
Synthetic: S (part-mean segmentation IoU, %), D (joint direction error, deg), C (joint position error), R (part rotation error, deg),
t (part translation error); eyeglasses on the corrected test split. Real world: OP-Align protocol, % of test scans within each
threshold (IoU75 / IoU50; J5/J10/J15 joint direction + position within 5 deg/5 cm etc.; P5/P10/P15 the same for part rotation +
translation). A value counts as equal when it matches the paper after rounding to the paper's precision.
Usage: python scripts/compile_tables.py   (from the repository root; env SCAPO_RESULTS, default log/results)"""
import glob, os, re
import numpy as np, pandas as pd
RES = os.environ.get('SCAPO_RESULTS', 'log/results')
SYN = ['laptop_h', 'safe', 'eyeglasses', 'oven', 'washing_machine']
REAL = ['basket_output', 'drawer_output', 'laptop_output', 'scissor_output', 'suitcase_output']
SEEDS = {'basket_output': 3, 'drawer_output': 2, 'laptop_output': 3, 'scissor_output': 3, 'suitcase_output': 2}
P_SCAPO = {'laptop_h': (93.41, 1.41, 0.076, 2.17, 0.082), 'safe': (89.83, 1.22, 0.052, 6.26, 0.057), 'eyeglasses': (68.19, 3.14, 0.045, 4.95, 0.128),
           'oven': (93.10, 4.70, 0.086, 5.60, 0.079), 'washing_machine': (78.35, 8.97, 0.114, 9.93, 0.083), 'mean': (84.98, 3.89, 0.075, 5.78, 0.086)}
P_OPA = {'laptop_h': (92.38, 1.46, 0.080, 2.87, 0.092), 'safe': (86.14, 1.34, 0.066, 6.54, 0.064), 'eyeglasses': (66.60, 3.28, 0.049, 4.65, 0.184),
         'oven': (90.84, 4.41, 0.092, 5.76, 0.123), 'washing_machine': (75.25, 10.47, 0.231, 11.83, 0.110), 'mean': (82.24, 4.60, 0.104, 6.73, 0.115)}
R_SCAPO = {'basket_output': (86.64, 99.11, 62.36, 93.32, 96.88, 0.00, 19.60, 52.34), 'drawer_output': (91.03, 96.09, 56.55, 85.29, 87.36, 19.31, 54.71, 88.28),
           'laptop_output': (98.79, 99.51, 92.23, 99.27, 98.30, 37.38, 74.51, 92.00), 'scissor_output': (95.49, 99.76, 53.92, 98.57, 99.52, 10.69, 47.27, 66.03),
           'suitcase_output': (87.50, 97.00, 47.50, 71.50, 97.50, 2.50, 27.50, 54.00), 'mean': (91.89, 98.29, 62.51, 89.59, 95.91, 13.98, 44.72, 70.53)}
R_OPASJ = {'basket_output': (83.74, 98.22, 60.13, 91.31, 95.76, 0.00, 18.71, 51.45), 'drawer_output': (88.74, 95.17, 54.71, 82.76, 85.52, 17.93, 52.18, 85.86),
           'laptop_output': (97.82, 98.54, 91.17, 97.33, 98.06, 36.17, 73.54, 90.53), 'scissor_output': (94.77, 99.21, 53.21, 97.39, 99.38, 9.54, 45.65, 64.55),
           'suitcase_output': (85.04, 94.75, 44.62, 69.89, 96.26, 1.26, 26.12, 51.71), 'mean': (90.02, 97.18, 61.37, 87.72, 92.73, 12.98, 43.24, 62.97)}
num = lambda s: [float(x) for x in re.findall(r'[-\d.]+', s)]


def syn(f):
    """metrics line of the epoch-200 block of a result file -> [S %, D, C, R, t] (part means)"""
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
    """OP-Align real-world protocol on an evaluation CSV: a scan counts if the MEAN over its parts (joints) of the errors is below
    the threshold (errors in OP-Align units, 5 cm == 0.5)"""
    d = pd.read_csv(f).apply(pd.to_numeric, errors='coerce')
    g = lambda p: d[[c for c in d.columns if c.startswith(p + '_') and c[len(p) + 1:].isdigit()]].values.mean(1)
    seg, J, Dr, R, T = g('seg'), g('joint'), g('direction'), g('rotation'), g('translation')
    ok = ~np.isnan(seg); o = [(seg[ok] > .75).mean() * 100, (seg[ok] > .5).mean() * 100]
    o += [((Dr[ok] < a) & (J[ok] < c)).mean() * 100 for a, c in [(5, .5), (10, 1.), (15, 1.5)]]
    o += [((R[ok] < a) & (T[ok] < c)).mean() * 100 for a, c in [(5, .5), (10, 1.), (15, 1.5)]]
    return o


def real(c, tag):
    fs = sorted(glob.glob(f'log/{c}_x_{tag}_test/model_*/csv/*_eval.csv'))
    return summ(fs[-1]) if fs else None                                  # latest evaluation


def mean(vs):
    vs = [v for v in vs if v]
    return ([sum(v[i] for v in vs) / len(vs) for i in range(len(vs[0]))], len(vs)) if vs else (None, 0)


def table(name, cats, cols, ours, paper, low, prec):
    print(f'\n{name}' + ''.join(f'{k:>9s}' for k in cols)); b = t = w = 0
    for c in cats:
        v, n = ours[c]; p = paper[c]
        print(f'  {c:16s} paper' + ''.join(f'{x:9.{prec(k)}f}' for x, k in zip(p, cols)))
        if v is None: print(f'  {"":16s} ours   (missing)'); continue
        print(f'  {"":16s} ours ' + ''.join(f'{x:9.{prec(k)}f}' for x, k in zip(v, cols)) + f'   (mean of {n})')
        for x, y, k in zip(v, p, cols):
            o, r = round(x, prec(k)), round(y, prec(k))
            if o == r: t += 1
            elif (o < r) == low(k): b += 1
            else: w += 1
    print(f'  ours vs SCAPO paper: better {b}, equal {t}, behind {w} of {b + t + w}')


ours = {c: mean([syn(f'{RES}/x_{c}_{T}_br.result') for T in ('st', 'sts2', 'sts3')]) for c in SYN}
table('Synthetic', SYN, ['S', 'D', 'C', 'R', 't'], ours, P_SCAPO, lambda k: k != 'S', lambda k: 3 if k in 'Ct' else 2)
ours = {c: mean([real(c, T + '_fvbr') for T in ['sj', 'sjs2', 'sjs3'][:SEEDS[c]]]) for c in REAL}
table('Real world', REAL, ['IoU75', 'IoU50', 'J5', 'J10', 'J15', 'P5', 'P10', 'P15'], ours, R_SCAPO, lambda k: False, lambda k: 2)
