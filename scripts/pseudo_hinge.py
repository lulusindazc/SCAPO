"""Completes revolute-part pseudo labels next to the hinge.
Usage: python scripts/pseudo_hinge.py <category> --seg <labels.pt> --joint <joint.pt> --out <out.pt> [--tau 0.08 --smin -0.12 --pivot cat|inst --parts 1]"""
import argparse, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pseudo_joint import load


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('category'); ap.add_argument('--seg', required=True); ap.add_argument('--joint', required=True)
    ap.add_argument('--out', required=True); ap.add_argument('--tau', type=float, default=0.08)
    ap.add_argument('--smin', type=float, default=-0.12); ap.add_argument('--pivot', default='cat')
    ap.add_argument('--parts', default='1', help='comma list of parts to complete (single-joint categories: 1)')
    a = ap.parse_args()
    X, R0, t0, names, *_ = load(a.category)
    ps = torch.load(a.seg); P0 = torch.stack([ps[n].long() for n in names])
    J = torch.load(a.joint); assert list(J['names']) == list(names)
    AX = J['axis'].float(); PV = J['pivot_cat_ds' if a.pivot == 'cat' else 'pivot_ds'].float()
    multi = AX.dim() == 2                      # several joints (pseudo_joint.py multi-joint files): part k uses joint k - 1

    def joint_of(k):
        ax = AX[k - 1] if multi else AX; ax = ax / ax.norm()
        piv = torch.einsum('bi,bij->bj', (PV[:, k - 1] if multi else PV) - t0, R0)
        e1 = torch.linalg.svd(torch.eye(3) - ax[:, None] * ax[None])[0][:, 0]; e1 = e1 - (e1 @ ax) * ax; e1 = e1 / e1.norm()
        return ax, piv, e1, torch.cross(ax, e1)
    parts = [int(k) for k in a.parts.split(',')]
    JK = {k: joint_of(k) for k in parts}
    Q = P0.clone(); n_add = 0
    for i in range(len(X)):
        x = X[i]
        claim = torch.zeros(len(x), dtype=torch.long) - 1
        for k in parts:
            ax, piv, e1, e2 = JK[k]
            v = x - piv[i]; h = v @ ax; u = v - h[:, None] * ax; rho = u.norm(dim=-1); phi = torch.atan2(u @ e2, u @ e1)
            D = P0[i] == k
            if D.sum() < 10: continue
            far = D & (rho > 0.4 * rho[D].quantile(0.95))
            if far.sum() < 5: continue
            pd = torch.atan2(torch.sin(phi[far]).mean(), torch.cos(phi[far]).mean())
            dr = torch.cos(pd) * e1 + torch.sin(pd) * e2; npp = torch.cross(ax, dr)
            s = u @ dr; dp = (u @ npp).abs()
            add = (P0[i] >= 0) & (P0[i] != k) & (s > a.smin) & (s < s[D].quantile(0.98)) & (dp < a.tau) & \
                  (h > h[D].quantile(0.01)) & (h < h[D].quantile(0.99))
            claim[add & (claim >= 0)] = -2                      # claimed by two parts: keep the original label
            claim[add & (claim == -1)] = k
        m = claim >= 0; Q[i][m] = claim[m]; n_add += int(m.sum())
    print(f'{a.category}: relabelled {n_add} points ({100 * n_add / Q.numel():.2f}%)')
    torch.save({n: Q[i].to(torch.int8) for i, n in enumerate(names)}, a.out)
    print('saved', a.out)


if __name__ == '__main__':
    main()
