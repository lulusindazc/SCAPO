"""Test-time check of each test frame for a 180-degree turn, against the training scans.
Usage: FV_OUT=<frames.pt> [FV_TRAIN_ROUNDS=1 FV_IT=4 FV_MARGIN=0] python scripts/s2_flipver.py train <Stage-2 args> --resume-path <ckpt> --s1_rot <frames>"""
import os, sys
import numpy as np, torch
sys.path.insert(0, os.getcwd()); sys.path.append(os.path.join(os.getcwd(), 'vgtk')); sys.path.insert(0, os.path.join(os.getcwd(), 'scripts'))
import SPConvNets.trainer_stage2 as T2
from SPConvNets.options import opt
from pseudo_joint import icp

E = os.environ.get
tr = T2.Trainer(opt); dev = opt.device
K, NB, NP, KEEP = int(E('FV_K', 8)), int(E('FV_BANK', 400)), int(E('FV_NP', 384)), float(E('FV_KEEP', 0.8))
TR, IT, MARGIN, PAX = int(E('FV_TRAIN_ROUNDS', 1)), int(E('FV_IT', 2)), float(E('FV_MARGIN', 0.0)), int(E('FV_PAX', 1))
CAT = opt.equi_settings.shape_type
src = opt.model.s1_rot; F = torch.load(src)
g = torch.Generator().manual_seed(0)


def tch(a, b, keep=KEEP):   # (P,n,3),(P,m,3) -> (P,)
    d = torch.cdist(a, b); da = d.min(-1)[0].sort(-1)[0]; db = d.min(-2)[0].sort(-1)[0]
    return da[:, :int(keep * da.shape[1])].mean(-1) + db[:, :int(keep * db.shape[1])].mean(-1)


def so3(Mx):   # (...,3,3)
    U, _, Vt = torch.linalg.svd(Mx); d = torch.sign(torch.det(U @ Vt))
    D = torch.diag_embed(torch.stack([torch.ones_like(d), torch.ones_like(d), d], -1)); return U @ D @ Vt


def ang(A, B):
    return torch.rad2deg(torch.acos((((A @ B.transpose(-1, -2)).diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1)))


def load(split):
    """canonical points (N,NP,3), frames R (N,3,3), t (N,3), names"""
    ds = tr.dataset.dataset if split == 'train' else tr.dataset_test.dataset
    lo = torch.utils.data.DataLoader(ds, batch_size=opt.test_batch_size, shuffle=False, num_workers=4)
    tab = {n: i for i, n in enumerate(F[split]['names'])}; S, Rs, ts, names = [], [], [], []
    for d in lo:
        for i, n in enumerate(d['name']):
            j = tab[n]; R = F[split]['R'][j].float(); t = F[split]['t'][j].float().reshape(3); X = d['pc'][i].float()
            S.append(((X - t) @ R.T)[torch.randint(len(X), (NP,), generator=g)]); Rs.append(R); ts.append(t); names.append(n)
    return torch.stack(S).to(dev), torch.stack(Rs), torch.stack(ts), names


AX = torch.tensor([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, -1, 0], [1, 0, 1], [1, 0, -1], [0, 1, 1], [0, 1, -1],
                   [1, 1, 1], [1, 1, -1], [1, -1, 1], [-1, 1, 1]], dtype=torch.float32, device=dev)
AX = AX / AX.norm(dim=1, keepdim=True); I3 = torch.eye(3, device=dev)


def verify(s, bank):
    """s (NP,3) canonical scan, bank (B,NP,3) canonical train scans -> rotation Q and translation q with s' = Q s + q (best candidate)"""
    mu = s.mean(0); A = torch.cat([AX, torch.linalg.svd(s - mu, full_matrices=False)[2]]) if PAX else AX
    G = torch.cat([I3[None], 2 * A[:, :, None] * A[:, None, :] - I3]); H = len(G)
    cand = (s - mu)[None] @ G.transpose(1, 2) + mu                                        # (H,NP,3)
    c0 = torch.stack([tch(cand[h][None].expand(len(bank), -1, -1), bank) for h in range(H)])   # (H,B)
    nn = c0.topk(K, largest=False, dim=1)[1]                                               # (H,K)
    srcp = cand[:, None].expand(-1, K, -1, -1).reshape(H * K, NP, 3).contiguous()
    Ri, ti, _ = icp(srcp, bank[nn.reshape(-1)].contiguous())
    Rm = so3(Ri.reshape(H, K, 3, 3).mean(1)); tm = ti.reshape(H, K, 3).mean(1)
    s2 = cand @ Rm.transpose(1, 2) + tm[:, None]
    c1 = tch(s2[:, None].expand(-1, K, -1, -1).reshape(H * K, NP, 3), bank[nn.reshape(-1)]).reshape(H, K).mean(1)
    cb = torch.gather(c0, 1, nn).mean(1); use = c1 < cb                                     # ICP kept only if it lowers the cost
    cost = torch.where(use, c1, cb); Rm = torch.where(use[:, None, None], Rm, I3[None].expand(H, 3, 3)); tm = torch.where(use[:, None], tm, torch.zeros_like(tm))
    h = int(cost.argmin())
    if h > 0 and not (cost[h] < cost[0] * (1 - MARGIN)): h = 0
    Q = Rm[h] @ G[h]; q = Rm[h] @ (mu - G[h] @ mu) + tm[h]                                 # s' = Rm (G (s - mu) + mu) + tm
    return Q, q, h


def apply(R, t, Q, q):   # s = R (x - t) -> s' = Q s + q = (Q R)(x - t') with t' = t - (Q R)^T q
    Rn = Q.cpu() @ R; return Rn, t - Rn.T @ q.cpu()


Str, Rtr, ttr, ntr = load('train'); Ste, Rte, tte, nte = load('test')
with torch.no_grad():
    for r in range(TR):
        new = Str.clone(); nturn = 0
        for j in range(len(Str)):
            oth = torch.cat([torch.arange(j), torch.arange(j + 1, len(Str))]); sub = oth[torch.randperm(len(oth), generator=g)[:NB]].to(dev)
            Q, q, h = verify(Str[j], Str[sub]); new[j] = Str[j] @ Q.T + q; nturn += int(h > 0)
            Rtr[j], ttr[j] = apply(Rtr[j], ttr[j], Q, q)
        Str = new; print(f'{CAT}: train round {r + 1}: turned {nturn}/{len(Str)}', flush=True)
    bank = Str[torch.randperm(len(Str), generator=g)[:NB].to(dev)]
    for r in range(IT):
        nturn = 0
        for j in range(len(Ste)):                                                          # each test scan on its own
            Q, q, h = verify(Ste[j], bank); Ste[j] = Ste[j] @ Q.T + q; nturn += int(h > 0)
            Rte[j], tte[j] = apply(Rte[j], tte[j], Q, q)
        print(f'{CAT}: test round {r + 1}: turned {nturn}/{len(Ste)}', flush=True)
for split, names, Rs, ts in (('train', ntr, Rtr, ttr), ('test', nte, Rte, tte)):
    if split == 'train' and TR == 0: continue
    tab = {n: i for i, n in enumerate(F[split]['names'])}
    for n, R, t in zip(names, Rs, ts):
        F[split]['R'][tab[n]] = R.to(F[split]['R'].dtype); F[split]['t'][tab[n]] = t.reshape(F[split]['t'][tab[n]].shape).to(F[split]['t'].dtype)
out = E('FV_OUT', src.replace('.pt', '_fv.pt'))
torch.save(F, out); print('saved', out)
