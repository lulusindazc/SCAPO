"""Frame change between two frame files of scripts/s1_reg.py (share of scans that moved by more than 5 / 10 degrees).
Usage: python scripts/s1_conv.py <frames A.pt> <frames B.pt>"""
import sys, torch
A, B = torch.load(sys.argv[1]), torch.load(sys.argv[2])


def so3(M):
    U, _, Vt = torch.linalg.svd(M); d = torch.sign(torch.det(U @ Vt))
    return U @ torch.diag(torch.stack([torch.ones_like(d), torch.ones_like(d), d])) @ Vt


def ang(X, Y):
    return torch.rad2deg(torch.acos((((X @ Y.transpose(-1, -2)).diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1)))


RA, RB = {}, {}
for s in ('train', 'test'):
    ia = {n: i for i, n in enumerate(A[s]['names'])}
    idx = [(ia[n], j) for j, n in enumerate(B[s]['names']) if n in ia]
    RA[s] = A[s]['R'][[i for i, _ in idx]].double(); RB[s] = B[s]['R'][[j for _, j in idx]].double()
G = so3(sum((RB[s] @ RA[s].transpose(1, 2)).sum(0) for s in RA))
out = []
for s in ('train', 'test', 'all'):
    a = torch.cat([ang(RB[k], G @ RA[k]) for k in RA]) if s == 'all' else ang(RB[s], G @ RA[s])
    out.append(f'{s} n {len(a)} moved>5 {100 * (a > 5).double().mean():.1f}% >10 {100 * (a > 10).double().mean():.1f}% median {a.median():.2f}')
print('global ' + f'{float(ang(G[None], torch.eye(3, dtype=G.dtype)[None])[0]):.2f}deg | ' + ' | '.join(out))
