"""Per-scan frame correction from planes fitted to the scan (real basket, laptop, scissors).
Usage: python scripts/s1_plane.py <category> <in frames.pt> <out frames.pt>
  env PLANE_MODE=one|two|box and the PLANE_* settings set in scripts/stage1_real.sh"""
import sys, os, numpy as np, torch
sys.path.insert(0, os.getcwd()); sys.path.append(os.path.join(os.getcwd(), 'vgtk'))
from SPConvNets.datasets.RealDataset import RealDataset
E = os.environ.get
c, fin, fout = sys.argv[1:4]
MAXA, MINF, TH = float(E('PLANE_MAX', 30)), float(E('PLANE_MINFRAC', 0.2)), float(E('PLANE_TH', 0.02))
MODE, HMIN, MINF2, YAW = E('PLANE_MODE', 'one'), float(E('PLANE_HMIN', 25)), float(E('PLANE_MINFRAC2', 0.1)), int(E('PLANE_YAW', 1))
FLIP, FLIP_MARGIN = int(E('PLANE_FLIP', 1)), float(E('PLANE_FLIP_MARGIN', 0.5))
FULL, FULL_MIN = int(E('PLANE_FULL', 0)), float(E('PLANE_FULL_MIN', 20))
dbar = None
ROOT = os.environ.get('SCAPO_REAL_ROOT', 'dataset')   # real-world data root (RealDataset default)


def plane(p, rng, it=400):
    th = TH * np.abs(p - p.mean(0)).max(); best = None
    for _ in range(it):
        q = p[rng.choice(len(p), 3, replace=False)]; n = np.cross(q[1] - q[0], q[2] - q[0])
        if np.linalg.norm(n) < 1e-12: continue
        n /= np.linalg.norm(n); inl = np.abs((p - q[0]) @ n) < th
        if best is None or inl.sum() > best.sum(): best = inl
    q = p[best] - p[best].mean(0)
    return np.linalg.svd(q, full_matrices=False)[2][-1], best.mean(), best, p[best].mean(0)


def planes(p, rng):  # [(normal, inlier fraction of the whole scan)] for one or two planes
    n1, f1, b1, c1 = plane(p, rng); out = [(n1, f1, c1)]
    if MODE == 'two' and (~b1).sum() > 50:
        n2, f2, _, c2 = plane(p[~b1], rng); out.append((n2, f2 * (~b1).mean(), c2))
    return out


def unit(v): return v / max(np.linalg.norm(v), 1e-12)


def robust_axis(m, signfree=True, it=5, th=15):
    a = np.linalg.svd(m, full_matrices=False)[2][0]
    for _ in range(it):
        s = np.sign(m @ a) if signfree else np.ones(len(m)); s[s == 0] = 1; mm = m * s[:, None]
        w = np.degrees(np.arccos(np.clip(mm @ a, -1, 1))) < th; a = unit(mm[w].mean(0))
    return a, w.mean()


def rot_to(u, v):  # minimal rotation taking unit u to unit v
    w = np.cross(u, v); s, cth = np.linalg.norm(w), float(u @ v)
    if s < 1e-12: return np.eye(3)
    K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]]) / s
    a = np.arctan2(s, cth); return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def ang(A, B): return np.degrees(np.arccos(np.clip((np.einsum('nij,nij->n', A, B) - 1) / 2, -1, 1)))


F = torch.load(fin); rng = np.random.default_rng(0); data = {}
if MODE == 'box':
    exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 's1_plane_box.py')).read()); sys.exit(0)
for sp in ('train', 'test'):
    ds = RealDataset(root=ROOT, npoints=1024, split=sp, shape_type=c); lut = {n: i for i, n in enumerate(F[sp]['names'])}
    data[sp] = []
    for f in ds.instance_list:
        if f['name'] not in lut: continue
        pl = planes(np.asarray(f['pc'], dtype=np.float64), rng)
        data[sp].append((lut[f['name']], pl, None))
Rtr = F['train']['R'].double().numpy()
a, wa = robust_axis(np.array([Rtr[i] @ pl[0][0] for i, pl, _ in data['train']]))   # first plane: the bigger one
if MODE == 'two':   # base = the more consistent of the two plane normals across the train scans
    a2, wa2 = robust_axis(np.array([Rtr[i] @ pl[1][0] for i, pl, _ in data['train'] if len(pl) > 1]))
    if wa2 > wa: a, wa = a2, wa2
print(f'{c}: category plane normal in the canonical frame {a.round(4)} (train inliers {wa * 100:.1f}%)')


def base_lid(Ri, pl):  # (base normal m sign-aligned with a, its fraction, lid normal or None) in the canonical frame
    ms = [(Ri @ n, fr, cc) for n, fr, cc in pl]; k = int(np.argmax([abs(m @ a) for m, _, _ in ms])); m, fr, cb = ms[k]
    m = m if m @ a >= 0 else -m; lid = ms[1 - k] if len(ms) > 1 else None
    if lid is not None and (lid[1] < MINF2 or not (HMIN < np.degrees(np.arccos(np.clip(abs(unit(lid[0]) @ m), 0, 1))) <= 90)): lid = None
    return m, fr, (None if lid is None else lid[0]), (None if lid is None else Ri @ (lid[2] - cb))   # last: lid - base offset


h = None
if MODE == 'two' and YAW:
    hs = []
    for i, pl, _ in data['train']:
        m, fr, l, _ = base_lid(Rtr[i], pl)
        if l is not None: Q = rot_to(m, a); hs.append(unit(np.cross(a, Q @ l)))
    h, wh = robust_axis(np.array(hs)); h = unit(h - (h @ a) * a)
    print(f'{c}: category hinge direction {h.round(4)} (from {len(hs)} train scans, inliers {wh * 100:.1f}%)')
for sp in ('train', 'test'):
    R = F[sp]['R'].double().numpy().copy(); R0 = R.copy(); ch, kept, yw = [], 0, []
    for i, pl, _ in data[sp]:
        m, fr, l, _ = base_lid(R[i], pl); Q = rot_to(m, a); d = np.degrees(np.arccos(np.clip(m @ a, -1, 1)))
        if d > MAXA or fr < MINF: kept += 1; continue
        R[i] = Q @ R[i]; ch.append(d)
        if h is not None and l is not None:
            g = unit(np.cross(a, Q @ l)); g = g if g @ h >= 0 else -g; y = np.degrees(np.arccos(np.clip(g @ h, -1, 1)))
            if y <= MAXA: R[i] = rot_to(g, h) @ R[i]; yw.append(y)
    if MODE == 'two' and h is not None and FLIP:   # front/back + up/down: lid offset (lid centroid - base centroid) vs the category offset
        G = [np.eye(3)] + [2 * np.outer(v, v) - np.eye(3) for v in (a, h, unit(np.cross(a, h)))]   # 180 deg about a, h, a x h
        offs = {}
        for i, pl, _ in data[sp]:
            _, _, l, o = base_lid(R[i], pl)
            if o is not None and np.linalg.norm(o) > 1e-6: offs[i] = unit(o)
        if sp == 'train': dbar, wd = robust_axis(np.array(list(offs.values())), signfree=False, th=45); print(f'{c}: category lid offset {dbar.round(3)} (inliers {wd * 100:.1f}%)')
        nf = 0
        for i, o in offs.items():
            sc = [(g @ o) @ dbar for g in G]; b = int(np.argmax(sc))
            if b and sc[b] - sc[0] > FLIP_MARGIN: R[i] = G[b] @ R[i]; nf += 1
        print(f'{c} {sp}: front/back / up-down flips applied to {nf} / {len(offs)} scans with a lid plane')
        if FULL:   # gross failures: rebuild the frame from the two planes alone (R [b, e, b x e] = [a, h, a x h])
            nfull = 0
            for i, pl, _ in data[sp]:
                if len(pl) < 2 or pl[1][1] < MINF2: continue
                ang_bl = np.degrees(np.arccos(np.clip(abs(pl[0][0] @ pl[1][0]), 0, 1)))
                if not (HMIN < ang_bl <= 90): continue
                cands = []
                for kb in (0, 1):
                    nb, cb, nl, cl = pl[kb][0], pl[kb][2], pl[1 - kb][0], pl[1 - kb][2]; e = unit(np.cross(nb, nl))
                    best = None
                    for s1 in (1, -1):
                        for s2 in (1, -1):
                            b_, e_ = s1 * nb, s2 * e; Rc = np.stack([a, h, np.cross(a, h)], 1) @ np.stack([b_, e_, np.cross(b_, e_)], 0)
                            sc = unit(Rc @ (cl - cb)) @ dbar
                            if best is None or sc > best[0]: best = (sc, Rc)
                    cands.append(best[1])
                dd = [np.degrees(np.arccos(np.clip((np.trace(Rc @ R[i].T) - 1) / 2, -1, 1))) for Rc in cands]
                k = int(np.argmin(dd))
                if dd[k] > FULL_MIN: R[i] = cands[k]; nfull += 1
            print(f'{c} {sp}: frames rebuilt from the two planes (registration off by > {FULL_MIN} deg): {nfull}')
    idx = [i for i, _, _ in data[sp]]
    print(f'{c} {sp}: corrected {len(ch)} / {len(idx)} frames (kept {kept}), tilt change median {np.median(ch):.2f} p90 {np.percentile(ch, 90):.2f} deg'
          + (f'; hinge yaw on {len(yw)}: median {np.median(yw):.2f} p90 {np.percentile(yw, 90):.2f}' if yw else ''))
    F[sp]['R'] = torch.tensor(R, dtype=F[sp]['R'].dtype)
torch.save(F, fout); print('saved', fout)
