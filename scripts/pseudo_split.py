"""Splits movable pseudo labels into parts grown from their hinges (eyeglasses).
Usage: python scripts/pseudo_split.py <category> [--seg <labels.pt>] [--out <out.pt>] [--r 0.06] [--k 8]"""
import argparse, os, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pseudo_seg import CATS, load, kmeans


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('category'); ap.add_argument('--seg', default=''); ap.add_argument('--out', default='')
    ap.add_argument('--r', type=float, default=0.06); ap.add_argument('--k', type=int, default=8); ap.add_argument('--nseed', type=int, default=30)
    a = ap.parse_args()
    P = CATS[a.category][1]; J = P - 1
    X, names = load(a.category, 'train'); B, n, _ = X.shape
    ps = torch.load(a.seg or f'log/pseudo/{a.category}.pt')
    lab = torch.stack([ps[nm].long() for nm in names])
    mov, base = lab >= 1, lab == 0
    # left/right axis of the base (frame): principal direction of all base points in the canonical frame
    allb = X[base]; u = torch.linalg.eigh(torch.cov((allb - allb.mean(0)).T))[1][:, -1]
    cb = allb.mean(0)
    print(f'{a.category}: base principal axis {u.numpy().round(3).tolist()}')
    out = lab.clone()
    for i in range(B):
        m = torch.nonzero(mov[i])[:, 0]
        if len(m) == 0: continue
        x = X[i][m]; cur = torch.full((len(m),), -1, dtype=torch.long)
        if base[i].any():                                            # seeds: movable points closest to the base
            d = torch.cdist(x, X[i][base[i]]).min(-1)[0]
            sd = d <= torch.maximum(torch.tensor(a.r), d.kthvalue(min(len(d), a.nseed))[0])
        else:
            sd = torch.ones(len(m), dtype=torch.bool)
        cur[sd] = ((x[sd] - cb) @ u > 0).long()                      # side of the frame -> part (2 movable parts)
        knn = torch.cdist(x, x).topk(min(a.k + 1, len(m)), largest=False)[1][:, 1:]
        for _ in range(len(m)):
            un = cur < 0
            if not un.any(): break
            nl = cur[knn[un]]                                        # labels of the neighbours
            votes = torch.stack([(nl == j).sum(-1) for j in range(J)], -1)
            got = votes.max(-1)[0] > 0
            if not got.any(): break
            idx = torch.nonzero(un)[:, 0][got]
            cur[idx] = votes[got].argmax(-1)
        if (cur < 0).any():
            lb = cur >= 0
            cur[~lb] = cur[lb][torch.cdist(x[~lb], x[lb]).argmin(-1)]
        out[i, m] = cur + 1
    print(f'coverage {(out >= 0).float().mean():.3f}')
    o = a.out or f'log/pseudo/{a.category}_s.pt'
    torch.save({nm: out[i].to(torch.int8) for i, nm in enumerate(names)}, o)
    print('saved', o)


if __name__ == '__main__':
    main()
