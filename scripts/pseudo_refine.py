"""Refines part pseudo labels by pairwise rigid motion between neighbouring training scans.
Usage: python scripts/pseudo_refine.py <category> [--seg <labels.pt>] [--out <out.pt>] [--rounds 4] [--base_icp 1]"""
import argparse, os, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pseudo_seg import CATS, load
from pseudo_joint import icp, sample_part


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('category'); ap.add_argument('--seg', default=''); ap.add_argument('--out', default='')
    ap.add_argument('--K', type=int, default=8); ap.add_argument('--rounds', type=int, default=4)
    ap.add_argument('--tau', type=float, default=0.05); ap.add_argument('--delta', type=float, default=0.002)
    ap.add_argument('--min_angle', type=float, default=8.0); ap.add_argument('--chunk', type=int, default=256)
    ap.add_argument('--base_icp', type=int, default=0, help='1 = the base hypothesis is the rigid motion of the base part '
                    '(trimmed ICP of the labelled base parts)')
    a = ap.parse_args()
    assert CATS[a.category][1] == 2, 'one movable part only'
    dev = 'cuda'
    X, names = load(a.category, 'train'); X = X.to(dev); B, n, _ = X.shape
    ps = torch.load(a.seg or f'log/pseudo/{a.category}.pt'); LAB = torch.stack([ps[nm].long() for nm in names]).to(dev)
    print(f'{a.category}: {B} instances; input coverage {(LAB >= 0).float().mean():.3f}')
    g = torch.Generator().manual_seed(0)
    with torch.no_grad():
        knn = torch.stack([torch.cdist(X[i], X[i]).topk(16, largest=False)[1] for i in range(B)])
        nb = torch.zeros(B, a.K, dtype=torch.long, device=dev)
        for i in range(B):
            d = torch.cat([torch.cdist(X[i].unsqueeze(0).expand(len(X[j:j + 256]), -1, -1), X[j:j + 256]).min(-1)[0]
                           for j in range(0, B, 256)])
            tc = d.sort(-1)[0][:, :n // 2].mean(-1); tc[i] = float('inf'); nb[i] = tc.topk(a.K, largest=False)[1]
        pairs = torch.stack([torch.arange(B, device=dev).repeat_interleave(a.K), nb.reshape(-1)], -1)
        for rnd in range(a.rounds):
            E = torch.zeros(B, n, device=dev); W = torch.zeros(B, n, device=dev)
            for s in range(0, len(pairs), a.chunk):
                pp = pairs[s:s + a.chunk]
                cnt = (LAB == 1).sum(-1)
                cb = (LAB == 0).sum(-1)
                pp = pp[(cnt[pp[:, 0]] >= 30) & (cnt[pp[:, 1]] >= 30) & (cb[pp[:, 0]] >= 30) & (cb[pp[:, 1]] >= 30)]
                if len(pp) == 0: continue
                src = torch.stack([sample_part(X[i], LAB[i] == 1, 256, g) for i in pp[:, 0].tolist()])
                tgt = torch.stack([sample_part(X[j], LAB[j] == 1, 256, g) for j in pp[:, 1].tolist()])
                R, t, _ = icp(src, tgt)
                ang = torch.rad2deg(torch.acos(((R.diagonal(dim1=1, dim2=2).sum(-1) - 1) / 2).clamp(-1, 1)))
                Xi, Xj = X[pp[:, 0]], X[pp[:, 1]]
                if a.base_icp:
                    sb = torch.stack([sample_part(X[i], LAB[i] == 0, 512, g) for i in pp[:, 0].tolist()])
                    tb = torch.stack([sample_part(X[j], LAB[j] == 0, 512, g) for j in pp[:, 1].tolist()])
                    Rb, tbb, _ = icp(sb, tb); rb = torch.cdist(Xi @ Rb.transpose(1, 2) + tbb[:, None], Xj).min(-1)[0]
                else:
                    rb = torch.cdist(Xi, Xj).min(-1)[0]
                rm = torch.cdist(Xi @ R.transpose(1, 2) + t[:, None], Xj).min(-1)[0]
                w = ((torch.minimum(rb, rm) < a.tau) & (ang[:, None] > a.min_angle)).float()
                E.index_add_(0, pp[:, 0], (rb - rm).clamp(-a.tau, a.tau) * w); W.index_add_(0, pp[:, 0], w)
            sc = E / W.clamp(min=1e-6)
            sc = torch.gather(sc.unsqueeze(1).expand(-1, n, -1), 2, knn).mean(-1)
            new = torch.full_like(LAB, -1); new[sc > a.delta] = 1; new[sc < -a.delta] = 0; new[W < 1] = -1
            LAB = torch.where(new >= 0, new, LAB)
            print(f'round {rnd}: coverage {(LAB >= 0).float().mean():.3f}, movable fraction {(LAB == 1).float().mean():.3f}')
    out = a.out or f'log/pseudo/{a.category}_r.pt'
    torch.save({nm: LAB[i].to(torch.int8).cpu() for i, nm in enumerate(names)}, out)
    print('saved', out)


if __name__ == '__main__':
    main()
