"""Stage-1 frames by registration of each scan to a bank of training scans.
Output {'train'/'test': {'names', 'R' (N,3,3), 't' (N,3)}}, canonical s = R (x - t); used by Stage 2 with --s1_rot.
Usage: python scripts/s1_reg.py <stage-1 trainer args>, settings as env S1REG_* (see scripts/stage1_reg.sh)"""
import os, sys
import numpy as np, torch
sys.path.insert(0, os.getcwd()); sys.path.append(os.path.join(os.getcwd(), 'vgtk'))
sys.path.insert(0, os.path.join(os.getcwd(), 'scripts'))
import SPConvNets.trainer_stage1 as T1
from SPConvNets.options import opt
from pseudo_joint import icp

opt.model.model = "I_RED_rd"
tr = T1.Trainer(opt); tr.model.eval(); dev = opt.device
E = os.environ.get
NREF, KSEL, IT = int(E('S1REG_REF', 32)), int(E('S1REG_KSEL', 8)), int(E('S1REG_IT', 3))
KEEP, NP = float(E('S1REG_KEEP', 0.8)), int(E('S1REG_NP', 384))
STARTS = E('S1REG_STARTS', 'id,s1').split(',')
CAT = opt.equi_settings.shape_type
SEG = E('S1REG_SEG', '')
BASE = int(E('S1REG_BASE', 1 if opt.equi_settings.dataset_type == 'Real' else 0))
PS = torch.load(SEG) if SEG and SEG != 'gt' else None


def group(kind):
    if kind == 'none':                       # pure consensus refinement from the start frame (no hypothesis search)
        return torch.eye(3)[None]
    if kind == 'local':                      # identity + rotations of +-S1REG_LOCAL deg about each axis (no symmetry flips)
        from scipy.spatial.transform import Rotation
        a = float(E('S1REG_LOCAL', 30)); rv = [np.zeros(3)]
        for k in range(3):
            for sg in (1, -1): v = np.zeros(3); v[k] = sg * np.radians(a); rv.append(v)
        return torch.tensor(Rotation.from_rotvec(np.stack(rv)).as_matrix(), dtype=torch.float32)
    if kind == 'ico':
        try:
            from scipy.spatial.transform import Rotation
            return torch.tensor(Rotation.create_group('I').as_matrix(), dtype=torch.float32)
        except Exception as e:
            print('icosahedral group unavailable (%s), using the cube group' % e)
    import itertools
    G = []
    for p in itertools.permutations(range(3)):
        for s in itertools.product((1, -1), repeat=3):
            M = np.zeros((3, 3)); M[range(3), p] = s
            if np.linalg.det(M) > 0: G.append(M)
    return torch.tensor(np.stack(G), dtype=torch.float32)


def collect(loader, use_seg=False):
    """-> X (N,NP,3) raw sample, Stage-1 R/t, names, and with use_seg: Xb (N,NP,3) a sample of the base-part points and
    F (N,NP) base flags of X (from S1REG_SEG)."""
    X, R1, t1, names, Xb, F = [], [], [], [], [], []
    g = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for data in loader:
            pc = data['pc'].to(dev)                                            # B,N,3 raw input
            out = tr.model.forward_full_base(pc.permute(0, 2, 1))
            idc = torch.randperm(pc.shape[1], generator=g)[:NP]; idx = idc.to(dev)
            X.append(pc[:, idx].cpu()); R1.append(so3(out['rot']).cpu()); t1.append(out['t'].reshape(-1, 3).cpu())
            names += list(data['name'])
            if use_seg:
                lab = data['label'].long() if SEG == 'gt' else torch.stack([PS[n].long() for n in data['name']])
                F.append(lab[:, idc] == BASE)
                for b in range(pc.shape[0]):
                    bi = torch.nonzero(lab[b] == BASE)[:, 0]
                    if len(bi) < 16: bi = torch.arange(pc.shape[1])
                    Xb.append(pc[b, bi[torch.randint(len(bi), (NP,), generator=g)].to(dev)].cpu())
    Xb = torch.stack(Xb) if use_seg else None; F = torch.cat(F) if use_seg else None
    return torch.cat(X), torch.cat(R1), torch.cat(t1), names, Xb, F


def transfer(Xq, Rq, tq, bX, bR, bt, bF):
    """Base flags of query clouds by majority vote of the nearest point of every bank instance, in the consensus frame."""
    Bk = frame(bX, bR, bt); Ff = bF.float().to(dev); out = []
    for i in range(len(Xq)):
        s = frame(Xq[i:i + 1].to(dev), Rq[i:i + 1].to(dev), tq[i:i + 1].to(dev))[0]
        nn_ = torch.cdist(s[None].expand(len(Bk), -1, -1).contiguous(), Bk).argmin(-1)        # K,NP
        out.append((torch.gather(Ff, 1, nn_).mean(0) > 0.5).cpu())
    return torch.stack(out)


def base_sample(X, M, g):
    out = []
    for i in range(len(X)):
        bi = torch.nonzero(M[i])[:, 0]
        if len(bi) < 16: bi = torch.arange(X.shape[1])
        out.append(X[i, bi[torch.randint(len(bi), (X.shape[1],), generator=g)]])
    return torch.stack(out)


def so3(R):  # project (...,3,3) onto rotations: the Stage-1 network output is not always orthonormal (det up to 12 seen)
    U, _, Vt = torch.linalg.svd(R)
    D = torch.ones(R.shape[:-1], device=R.device, dtype=R.dtype); D[..., 2] = torch.sign(torch.det(U @ Vt))
    return U @ torch.diag_embed(D) @ Vt


def frame(x, R, t):  # x (...,n,3), R (...,3,3), t (...,3) -> s = R (x - t) in row form
    return (x - t.unsqueeze(-2)) @ R.transpose(-1, -2)


def ang(A, B):
    return torch.acos((((A @ B.transpose(-1, -2)).diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1)) * 180 / np.pi


def chordal_mean(Rs, th=10.0, it=3):
    w = torch.ones(len(Rs), device=Rs.device)
    for _ in range(it):
        U, _, Vt = torch.linalg.svd((w[:, None, None] * Rs).sum(0))
        M = U @ Vt
        if torch.det(M) < 0: U[:, -1] *= -1; M = U @ Vt
        w = (ang(Rs, M[None].expand_as(Rs)) < th).float()
        if w.sum() < 3: w = torch.ones_like(w)
    return M, w


def tchamfer(A, B):  # A (P,n,3), B (P,n,3) -> (P,) trimmed one-sided Chamfer
    d = torch.cdist(A, B).min(-1)[0]
    return d.sort(-1)[0][:, :int(KEEP * A.shape[1])].mean(-1)


def solve(x, Rs, ts, bank, ksel_idx):
    """x (NP,3) one instance; Rs (H,3,3), ts (H,3) hypotheses; bank (K,NP,3) -> R (3,3), t (3,), cost."""
    H = len(Rs); S = frame(x[None].expand(H, -1, -1), Rs, ts)                      # H,NP,3
    Bk = bank[ksel_idx]; K = len(Bk)
    _, _, d = icp(S.repeat_interleave(K, 0).contiguous(), Bk.repeat(H, 1, 1).contiguous(), it=15, keep=KEEP)
    cost = d.reshape(H, K).median(-1)[0]; h = cost.argmin()
    Rh, th = Rs[h], ts[h]; s = S[h]
    Ri, ti, di = icp(s[None].expand(len(bank), -1, -1).contiguous(), bank, it=30, keep=KEEP)
    M, w = chordal_mean(Ri)
    tc = (ti * w[:, None]).sum(0) / w.sum()
    R = so3(M @ Rh)
    t = th - tc @ R                                                                  # s' = M s + tc = R (x - t)
    if not (torch.isfinite(R).all() and torch.isfinite(t).all() and t.norm() < 3):   # degenerate fit: keep the hypothesis
        R, t = so3(Rh), th
    return R, t, cost[h]


def run_split(X, starts_R, starts_t, cur_R, cur_t, bank_R, bank_t, bank_X, use_starts, rng, tag, ref=None):
    G = GRP.to(dev); out_R, out_t, costs = [], [], []
    bank_all = frame(bank_X, bank_R, bank_t)                                          # K,NP,3 in the consensus frame
    for i in range(len(X)):
        bank = bank_all if ref is None else bank_all[torch.tensor(ref != i, device=dev)]   # never register to itself
        cand_R, cand_t = [], []
        bases = [(sR[i], st[i]) for sR, st in zip(starts_R, starts_t)] if use_starts else []
        if cur_R is not None: bases.append((cur_R[i], cur_t[i]))
        for R0, t0 in bases:
            cand_R.append(G @ R0.to(dev)); cand_t.append(t0.to(dev).expand(len(G), 3))
        ks = torch.tensor(rng.choice(len(bank), min(KSEL, len(bank)), replace=False), device=dev)
        R, t, c = solve(X[i].to(dev), torch.cat(cand_R), torch.cat(cand_t), bank, ks)
        out_R.append(R.cpu()); out_t.append(t.cpu()); costs.append(c.item())
        if (i + 1) % 200 == 0: print(f'  {tag}: {i + 1}/{len(X)}', flush=True)
    return torch.stack(out_R), torch.stack(out_t), np.array(costs)


GRP = group(E('S1REG_GROUP', 'ico'))
print(f'{CAT}: group of {len(GRP)} rotations, starts {STARTS}, bank {NREF}, select on {KSEL}, keep {KEEP}, {IT} rounds')
Xtr, R1tr, t1tr, ntr, Xbtr, Ftr = collect(tr.dataset, use_seg=bool(SEG))
Xte, R1te, t1te, nte, _, _ = collect(tr.dataset_test)
XRtr = Xbtr if SEG else Xtr                                   # the clouds the train instances register with
I3 = torch.eye(3)
def start_frames(X, R1, t1):
    R, t = [], []
    for s in STARTS:
        if s == 'id': R.append(I3.expand(len(X), 3, 3).clone()); t.append(X.mean(1))
        elif s == 's1': R.append(R1); t.append(t1)
    return R, t
sRtr, sttr = start_frames(Xtr, R1tr, t1tr); sRte, stte = start_frames(Xte, R1te, t1te)

rng = np.random.RandomState(0)
with torch.no_grad():
    # bootstrap: the start whose frames agree best across instances
    pr = torch.tensor(rng.choice(len(Xtr), (256, 2)))
    agree = [tchamfer(frame(XRtr[pr[:, 0]], R[pr[:, 0]], t[pr[:, 0]]).to(dev),
                      frame(XRtr[pr[:, 1]], R[pr[:, 1]], t[pr[:, 1]]).to(dev)).median().item() for R, t in zip(sRtr, sttr)]
    b = int(np.argmin(agree)); print(f'bootstrap start: {STARTS[b]} (pair agreement {dict(zip(STARTS, np.round(agree, 4)))})')
    cR, ct = sRtr[b].clone(), sttr[b].clone()
    for it in range(IT):
        ref = rng.choice(len(Xtr), min(NREF, len(Xtr)), replace=False)
        nR, nt, cost = run_split(XRtr, sRtr, sttr, cR, ct, cR[ref].to(dev), ct[ref].to(dev), XRtr[ref].to(dev),
                                 it == 0, rng, f'train round {it}', ref=ref)
        mv = ang(nR, cR); cR, ct = nR, nt
        print(f'train round {it}: median change {mv.median():.2f} deg, changed >20 deg {100 * (mv > 20).float().mean():.1f}%, '
              f'median cost {np.median(cost):.4f}')
    ref = rng.choice(len(Xtr), min(NREF, len(Xtr)), replace=False)
    # test whole-shape step: optional own hypothesis group / trimming (S1REG_TEST_WGROUP, S1REG_TEST_KEEP)
    GRP = group(E('S1REG_TEST_WGROUP', E('S1REG_GROUP', 'ico'))); KEEP = float(E('S1REG_TEST_KEEP', KEEP))
    print(f'{CAT}: test whole-shape search over {len(GRP)} rotations per start, keep {KEEP}', flush=True)
    Rte, tte, _ = run_split(Xte, sRte, stte, None, None, cR[ref].to(dev), ct[ref].to(dev), Xtr[ref].to(dev), True, rng, 'test')
    KEEP = float(E('S1REG_KEEP', 0.8))
    if SEG:
        Mte = transfer(Xte, Rte, tte, Xtr[ref].to(dev), cR[ref].to(dev), ct[ref].to(dev), Ftr[ref])
        Xbte = base_sample(Xte, Mte, torch.Generator().manual_seed(1))
        GRP = group(E('S1REG_TEST_GROUP', 'none'))
        Rte, tte, _ = run_split(Xbte, sRte, stte, Rte, tte, cR[ref].to(dev), ct[ref].to(dev), Xbtr[ref].to(dev), False, rng,
                                'test base refine')
out = E('S1REG_OUT', f'log/s1reg/{CAT}.pt')
os.makedirs(os.path.dirname(out), exist_ok=True)
torch.save({'train': {'names': ntr, 'R': cR, 't': ct}, 'test': {'names': nte, 'R': Rte, 't': tte}}, out)
print('saved', out)
