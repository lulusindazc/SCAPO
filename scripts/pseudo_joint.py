"""Joint pseudo labels (axis, pivot, angle) from pairwise registration of the movable parts.
Usage: python scripts/pseudo_joint.py <category> [--K 6] [--seg <labels.pt>] [--out <joint.pt>]"""
import argparse, os, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pseudo_seg import CATS, ROOT, normalize_to_box, frame_override
import glob


def load(cat):
    p, _ = CATS[cat]
    fs = sorted(glob.glob(os.path.join(ROOT, p, cat, 'train', '*.pt')))
    X, R0s, t0s, names = [], [], [], []
    fr = frame_override('train')                     # env PSEUDO_FRAMES: frames of scripts/s1_reg.py
    for f in fs:
        d = torch.load(f)
        pc, cen, fd = normalize_to_box(d['pc'].float())
        R0, t0 = fr[os.path.basename(f)[:-3]]
        X.append((pc - t0) @ R0); R0s.append(R0); t0s.append(t0)
        names.append(os.path.basename(f)[:-3])
    return torch.stack(X), torch.stack(R0s), torch.stack(t0s), names


def kabsch(a, b, w):  # batched: a,b (P,M,3), w (P,M) -> R (P,3,3), t (P,3) with b ~ a R^T + t
    w = w / w.sum(-1, keepdim=True).clamp(min=1e-8)
    ca, cb = (w[..., None] * a).sum(1), (w[..., None] * b).sum(1)
    H = ((a - ca[:, None]) * w[..., None]).transpose(1, 2) @ (b - cb[:, None])
    U, S, Vt = torch.linalg.svd(H)
    dd = torch.sign(torch.det(Vt.transpose(1, 2) @ U.transpose(1, 2)))
    D = torch.diag_embed(torch.stack([torch.ones_like(dd), torch.ones_like(dd), dd], -1))
    R = Vt.transpose(1, 2) @ D @ U.transpose(1, 2)
    return R, cb - (R @ ca[..., None])[..., 0]


def icp(src, tgt, it=40, keep=0.8):  # src (P,M,3), tgt (P,M,3)
    P = src.shape[0]
    R = torch.eye(3, device=src.device).expand(P, 3, 3).clone(); t = tgt.mean(1) - src.mean(1)
    for _ in range(it):
        y = src @ R.transpose(1, 2) + t[:, None]
        dist, idx = torch.cdist(y, tgt).min(-1)
        w = (dist <= dist.quantile(keep, dim=-1, keepdim=True)).float()
        R, t = kabsch(src, torch.gather(tgt, 1, idx[..., None].expand(-1, -1, 3)), w)
    y = src @ R.transpose(1, 2) + t[:, None]
    dist = torch.cdist(y, tgt).min(-1)[0].sort(-1)[0][:, :int(keep * src.shape[1])].mean(-1)
    return R, t, dist


def sample_part(x, m, M, g):  # x (n,3), m (n,) bool -> (M,3) sampled with replacement
    idx = torch.nonzero(m)[:, 0]
    return x[idx[torch.randint(len(idx), (M,), generator=g, device='cpu').to(x.device)]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('category'); ap.add_argument('--K', type=int, default=6); ap.add_argument('--M', type=int, default=256)
    ap.add_argument('--seg', default=''); ap.add_argument('--out', default=''); ap.add_argument('--chunk', type=int, default=512)
    ap.add_argument('--min_angle', type=float, default=8.0)
    a = ap.parse_args()
    P = CATS[a.category][1]; dev = 'cuda'
    X, R0, t0, names = load(a.category)
    ps = torch.load(a.seg or f'log/pseudo/{a.category}.pt')
    LAB_all = torch.stack([ps[nm].long() for nm in names])
    X = X.to(dev); B, n, _ = X.shape
    res = [joint_for_part(a, X, (LAB_all == k).long(), f'{a.category} part {k}')
           for k in range(1, P)]
    R0d, t0d = R0.to(dev), t0.to(dev)
    out = a.out or f'log/pseudo/{a.category}_joint.pt'
    st = (lambda v: v[0]) if P == 2 else (lambda v: torch.stack(v, 1))   # 1 joint: (B,3); else (B,J,...)
    axes = [r[0] for r in res]; pivots = [r[1] for r in res]; cps = [r[2] for r in res]
    torch.save({'axis': st([x.cpu() for x in axes]) if P == 2 else torch.stack([x.cpu() for x in axes]), 'names': names,
                'pivot_ds': st([(torch.einsum('bij,bj->bi', R0d, pv) + t0d).cpu() for pv in pivots]),
                'axis_ds': st([torch.einsum('bij,j->bi', R0d, ax).cpu() for ax in axes]),
                'pivot_cat_ds': st([(torch.einsum('bij,j->bi', R0d, cp) + t0d).cpu() for cp in cps]),
                'alpha': st([r[3].cpu() for r in res]), 'comp': st([r[4] for r in res])}, out)
    print('saved', out)


def joint_for_part(a, X, LAB, tagname):
    """LAB: (B,n) 1 = this movable part. Returns category axis, per-instance pivot (B,3), category pivot, alpha, comp."""
    dev = X.device; B, n, _ = X.shape
    # shape neighbours (trimmed Chamfer)
    nb = torch.zeros(B, a.K, dtype=torch.long)
    with torch.no_grad():
        for i in range(B):
            d = torch.cat([torch.cdist(X[i].unsqueeze(0).expand(len(X[j:j + 256]), -1, -1), X[j:j + 256]).min(-1)[0]
                           for j in range(0, B, 256)])
            tc = d.sort(-1)[0][:, :n // 2].mean(-1); tc[i] = float('inf')
            nb[i] = tc.topk(a.K, largest=False)[1].cpu()
    pairs = torch.stack([torch.arange(B).repeat_interleave(a.K), nb.reshape(-1)], -1)
    ok = torch.tensor([(LAB[i] == 1).sum() >= 30 and (LAB[j] == 1).sum() >= 30 for i, j in pairs.tolist()])
    pairs = pairs[ok]
    g = torch.Generator().manual_seed(0)
    Rs, ts = [], []
    for s in range(0, len(pairs), a.chunk):
        pp = pairs[s:s + a.chunk]
        src = torch.stack([sample_part(X[i], (LAB[i] == 1).to(dev), a.M, g) for i in pp[:, 0].tolist()])
        tgt = torch.stack([sample_part(X[j], (LAB[j] == 1).to(dev), a.M, g) for j in pp[:, 1].tolist()])
        R, t, _ = icp(src, tgt); Rs.append(R); ts.append(t)
    R = torch.cat(Rs); t = torch.cat(ts)
    ang = torch.acos(((R.diagonal(dim1=1, dim2=2).sum(-1) - 1) / 2).clamp(-1, 1))
    ax = torch.stack([R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]], -1)
    ax = ax / ax.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    big = ang > torch.deg2rad(torch.tensor(a.min_angle, device=dev))
    # category axis: principal direction of the (sign-free) pair axes, refined on the inliers
    A = ax[big]; ev, evec = torch.linalg.eigh(A.T @ A); axis = evec[:, -1]
    for _ in range(3):
        sgn = torch.sign(A @ axis); inl = torch.rad2deg(torch.acos((A * sgn[:, None] @ axis).clamp(max=1))) < 10
        axis = (A[inl] * sgn[inl, None]).mean(0); axis = axis / axis.norm()
    # pair pivots (point on the screw axis, orthogonal to the category axis) and signed relative angles
    sg = torch.sign(ax @ axis)
    inl_all = big & (torch.rad2deg(torch.acos((ax * sg[:, None] @ axis).clamp(max=1))) < 10)
    Aeq = torch.cat([torch.eye(3, device=dev).expand(len(R), 3, 3) - R, axis.expand(len(R), 1, 3)], 1)
    beq = torch.cat([t, torch.zeros(len(R), 1, device=dev)], -1)
    piv = torch.linalg.lstsq(Aeq, beq[..., None]).solution[..., 0]
    theta = ang * sg                                   # rotation of i's part onto j's, about +axis
    # per-instance pivot: median over its inlier pairs (both directions), fall back to the category median
    pivot = torch.zeros(B, 3, device=dev); pi, pj = pairs[:, 0].to(dev), pairs[:, 1].to(dev)
    cat_piv = piv[inl_all].median(0)[0]
    for i in range(B):
        m = inl_all & ((pi == i) | (pj == i))
        pivot[i] = piv[m].median(0)[0] if m.sum() >= 2 else cat_piv
    # angle synchronisation: alpha_j - alpha_i = theta_ij on the inlier small-angle-safe pairs (graph Laplacian)
    use = inl_all | (~big)                             # small rotations are informative about the angle (~0)
    e_i, e_j, th = pi[use], pj[use], torch.where(big[use], theta[use], torch.zeros_like(theta[use]))
    L = torch.zeros(B, B, device=dev); bb = torch.zeros(B, device=dev)
    L.index_put_((e_i, e_i), torch.ones_like(th), accumulate=True); L.index_put_((e_j, e_j), torch.ones_like(th), accumulate=True)
    L.index_put_((e_i, e_j), -torch.ones_like(th), accumulate=True); L.index_put_((e_j, e_i), -torch.ones_like(th), accumulate=True)
    bb.index_put_((e_j,), th, accumulate=True); bb.index_put_((e_i,), -th, accumulate=True)
    # connected components
    comp = -torch.ones(B, dtype=torch.long); adj = [[] for _ in range(B)]
    for u, v in zip(e_i.tolist(), e_j.tolist()): adj[u].append(v); adj[v].append(u)
    cid = 0
    for s0 in range(B):
        if comp[s0] >= 0: continue
        st = [s0]; comp[s0] = cid
        while st:
            u = st.pop()
            for v in adj[u]:
                if comp[v] < 0: comp[v] = cid; st.append(v)
        cid += 1
    alpha = torch.zeros(B, device=dev)
    for k in range(cid):
        idx = torch.nonzero(comp == k)[:, 0].to(dev)
        if len(idx) < 2: continue
        Lk = L[idx][:, idx] + 1e-6 * torch.eye(len(idx), device=dev)
        al = torch.linalg.solve(Lk, bb[idx]); alpha[idx] = al - al.mean()
    print(f'{tagname}: {B} instances, {len(pairs)} pairs, {cid} components')
    return axis, pivot, cat_piv, alpha, comp


if __name__ == '__main__':
    main()
