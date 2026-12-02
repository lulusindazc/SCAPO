"""Part pseudo labels from cross-instance motion consistency.
Usage: python scripts/pseudo_seg.py <category> [--out <labels.pt>] [--K 32] [--q 0.5] [--band 1.2]
Output: {scan name: int8 (npoints,)}, 0 = base, 1..P-1 = movable parts, -1 = ignore."""
import argparse, glob, os, sys
import torch

ROOT = os.environ.get('SCAPO_LIGHT_ROOT', 'dataset/pc')   # synthetic data root (LightDataset default)
CATS = {'laptop_h': ('partial', 2), 'safe': ('partial', 2), 'oven': ('full', 2), 'washing_machine': ('full', 2),
        'eyeglasses': ('full', 3)}


def normalize_to_box(x):  # same as datasets.data_utils.normalize_to_box_light for one (n, 3) cloud
    mx, mn = x.max(0, keepdim=True)[0], x.min(0, keepdim=True)[0]
    cen = (mx + mn) / 2
    fd = (x - cen).abs().max()
    return (x - cen) / (fd + 1e-6), cen.reshape(3), fd


def frame_override(split):
    """env PSEUDO_FRAMES=<frames .pt> of scripts/s1_reg.py (s = R (x - t)) -> {name: (R0, t0)} with X = (x - t0) @ R0."""
    fp = os.environ.get('PSEUDO_FRAMES', '')
    assert fp, 'set PSEUDO_FRAMES to a frame file of scripts/s1_reg.py'
    d = torch.load(fp)[split]
    return {n: (d['R'][i].float().T, d['t'][i].float()) for i, n in enumerate(d['names'])}


def load(cat, split):
    p, _ = CATS[cat]
    fs = sorted(glob.glob(os.path.join(ROOT, p, cat, split, '*.pt')))
    X, names = [], []
    fr = frame_override(split)
    for f in fs:
        d = torch.load(f)
        pc, cen, fd = normalize_to_box(d['pc'].float())
        R, t = fr[os.path.basename(f).replace('.pt', '')]
        X.append((pc - t) @ R)                      # canonical frame
        names.append(os.path.basename(f).replace('.pt', ''))
    return torch.stack(X), names


def nn_dist(a, b):  # a (n,3), b (M,n,3) -> (M,n)
    return torch.cdist(a.unsqueeze(0).expand(b.shape[0], -1, -1), b).min(-1)[0]


def sim_icp(src, tgt, it=40, keep=0.7):
    """Batched trimmed similarity ICP (rotation, translation and scale): src, tgt (P,M,3) -> src aligned onto tgt.
    Scale matters: every cloud is normalised by its own bounding box, which changes with the articulation."""
    P = src.shape[0]; dev = src.device
    R = torch.eye(3, device=dev).expand(P, 3, 3).clone(); sc = torch.ones(P, device=dev); t = tgt.mean(1) - src.mean(1)
    for _ in range(it):
        y = sc[:, None, None] * src @ R.transpose(1, 2) + t[:, None]
        d, ix = torch.cdist(y, tgt).min(-1)
        w = (d <= d.quantile(keep, dim=-1, keepdim=True)).float(); w = w / w.sum(-1, keepdim=True)
        b = torch.gather(tgt, 1, ix[..., None].expand(-1, -1, 3))
        ca, cb = (w[..., None] * src).sum(1), (w[..., None] * b).sum(1)
        A, Bm = src - ca[:, None], b - cb[:, None]
        U, Sg, Vt = torch.linalg.svd((A * w[..., None]).transpose(1, 2) @ Bm)
        D = torch.ones(P, 3, device=dev); D[:, 2] = torch.sign(torch.det(Vt.transpose(1, 2) @ U.transpose(1, 2)))
        R = Vt.transpose(1, 2) @ torch.diag_embed(D) @ U.transpose(1, 2)
        sc = (Sg * D).sum(-1) / (w * (A * A).sum(-1)).sum(-1).clamp(min=1e-8)
        t = cb - sc[:, None] * (ca[:, None] @ R.transpose(1, 2))[:, 0]
    return sc[:, None, None] * src @ R.transpose(1, 2) + t[:, None]


def kmeans(x, k, it=50):
    c = x[torch.randperm(x.shape[0], generator=torch.Generator().manual_seed(0))[:k].to(x.device)]
    for _ in range(it):
        a = torch.cdist(x, c).argmin(-1)
        c = torch.stack([x[a == j].mean(0) if (a == j).any() else c[j] for j in range(k)])
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('category'); ap.add_argument('--out', default='')
    ap.add_argument('--K', type=int, default=32); ap.add_argument('--q', type=float, default=0.5)
    ap.add_argument('--band', type=float, default=1.2); ap.add_argument('--chunk', type=int, default=256)
    ap.add_argument('--align_keep', type=float, default=0.7, help='trim fraction of the neighbour alignment')
    ap.add_argument('--pool', type=int, default=0, help='with --align: align this many nearest candidates and keep the K '
                    'best after alignment (aligned trimmed Chamfer), so that frame errors do not pick other objects (0 = off)')
    ap.add_argument('--align_scale', type=int, default=1, help='1 = similarity (with scale) alignment, 0 = rigid')
    ap.add_argument('--align', type=int, default=0, help='ICP iterations aligning every selected neighbour to the '
                    'instance (trimmed to --q, i.e. on the best-matching part = the base) before the motion score; '
                    'makes the score robust to canonical-frame errors of a predicted Stage-1 frame (0 = off)')
    a = ap.parse_args()
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    if a.align:
        from pseudo_joint import icp
    X, names = load(a.category, 'train')
    X = X.to(dev); B, n, _ = X.shape; P = CATS[a.category][1]
    score = torch.zeros(B, n, device=dev)
    with torch.no_grad():
        for i in range(B):
            d = torch.cat([nn_dist(X[i], X[j:j + a.chunk]) for j in range(0, B, a.chunk)])   # B,n
            tc = d.sort(-1)[0][:, :int(a.q * n)].mean(-1); tc[i] = float('inf')
            nb = tc.topk(a.K, largest=False)[1]
            if a.align:
                cand = tc.topk(max(a.pool, a.K), largest=False)[1] if a.pool else nb
                src = X[cand]; tgt = X[i][None].expand(len(cand), -1, -1).contiguous()
                if a.align_scale:
                    al = sim_icp(src, tgt, it=a.align, keep=a.align_keep)
                else:
                    Ra, ta, _ = icp(src, tgt, it=a.align, keep=a.align_keep); al = src @ Ra.transpose(1, 2) + ta[:, None]
                d_nb = torch.cdist(tgt, al).min(-1)[0]
                if a.pool:
                    tca = d_nb.sort(-1)[0][:, :int(a.align_keep * n)].mean(-1)
                    d_nb = d_nb[tca.topk(a.K, largest=False)[1]]
                score[i] = d_nb.median(0)[0]
            else:
                score[i] = d[nb].median(0)[0]
        knn = torch.stack([torch.cdist(X[i], X[i]).topk(16, largest=False)[1] for i in range(B)])
        score = torch.gather(score.unsqueeze(1).expand(-1, n, -1), 2, knn).mean(-1)
    t = 1.5 * score.flatten().median()
    lab = (score > t).long()
    if P > 2:   # split the movable points into P-1 parts with category-level k-means on canonical coordinates
        c = kmeans(X[lab == 1], P - 1)
        lab = torch.where(lab == 1, 1 + torch.cdist(X, c.unsqueeze(0).expand(B, -1, -1)).argmin(-1), lab)
    lab = torch.where((score > t / a.band) & (score < t * a.band), torch.full_like(lab, -1), lab)
    conf = lab >= 0
    print(f'{a.category}: {B} instances, threshold {t:.4f}, labelled {conf.float().mean():.3f}, '
          f'part fractions {[round((lab == k).float().mean().item(), 3) for k in range(P)]}')
    out = a.out or f'log/pseudo/{a.category}.pt'
    os.makedirs(os.path.dirname(out), exist_ok=True)
    torch.save({nm: lab[i].to(torch.int8).cpu() for i, nm in enumerate(names)}, out)
    print('saved', out)


if __name__ == '__main__':
    main()
