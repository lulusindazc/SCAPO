"""Moves the Stage-1 shape prior into the frame of scripts/s1_reg.py.
Usage: python scripts/s1reg_prior.py <stage-1 trainer args>, env S1REG_IN, PRIOR_IN, PRIOR_OUT, PRIOR_NEAR (see scripts/stage1_reg.sh)"""
import os, sys, shutil
import numpy as np, torch
sys.path.insert(0, os.getcwd()); sys.path.append(os.path.join(os.getcwd(), 'vgtk'))
sys.path.insert(0, os.path.join(os.getcwd(), 'scripts'))
import open3d as o3d
import SPConvNets.trainer_stage1 as T1
from SPConvNets.options import opt
from pseudo_joint import icp

opt.model.model = "I_RED_rd"
tr = T1.Trainer(opt); dev = opt.device
E = os.environ.get
CAT = opt.equi_settings.shape_type
IN = E('S1REG_IN', f'log/s1reg/{CAT}.pt')
PIN, POUT = E('PRIOR_IN', f'log/s1pre/{CAT}/viz_cano'), E('PRIOR_OUT', f'log/s1regpre/{CAT}/viz_cano')
K, NP, KEEP = int(E('PRIOR_K', 64)), int(E('PRIOR_NP', 512)), float(E('PRIOR_KEEP', 0.8))


def ang(A, B):
    return torch.acos((((A @ B.transpose(-1, -2)).diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1)) * 180 / np.pi


def chordal_mean(Rs, th=10.0, it=3):
    w = torch.ones(len(Rs), device=Rs.device)
    for _ in range(it):
        U, _, Vt = torch.linalg.svd((w[:, None, None] * Rs).sum(0))
        if torch.det(U @ Vt) < 0: U[:, -1] *= -1
        M = U @ Vt
        w = (ang(Rs, M[None].expand_as(Rs)) < th).float()
        if w.sum() < 3: w = torch.ones_like(w)
    return M, w


def mode_rot(C):
    k = torch.stack([(ang(C, C[i:i + 1].expand_as(C)) < 10).sum() for i in range(len(C))])
    return chordal_mean(C[ang(C, C[k.argmax()][None].expand_as(C)) < 10])[0]


from scipy.spatial.transform import Rotation
G = torch.tensor(Rotation.create_group('I').as_matrix(), dtype=torch.float32, device=dev)

d = torch.load(IN)['train']; lut = {n: i for i, n in enumerate(d['names'])}
S, Ms, g = [], [], torch.Generator().manual_seed(0)
tr.model.eval()
with torch.no_grad():
    for data in tr.dataset:
        pc = data['pc']; ii = [lut[n] for n in data['name']]
        R, t = d['R'][ii], d['t'][ii]
        idx = torch.randperm(pc.shape[1], generator=g)[:NP]
        S.append((pc[:, idx] - t[:, None]) @ R.transpose(1, 2))
        R1 = tr.model.forward_full_base(pc.to(dev).permute(0, 2, 1))['rot'].cpu(); U_, _, V_ = torch.linalg.svd(R1); R1 = U_ @ V_   # orthonormal
        Ms.append(R @ R1.transpose(1, 2))                          # Stage-1 frame -> s1_reg frame, per instance
S, Ms = torch.cat(S), torch.cat(Ms)
Ms1 = mode_rot(Ms)                                                  # the prior lives in the Stage-1 frame
print(f'{CAT}: Stage-1 -> s1_reg frame mode: {100 * (ang(Ms, Ms1[None].expand_as(Ms)) < 20).float().mean():.1f}% of instances within 20 deg')
sel = torch.randperm(len(S), generator=g)[:K]; Sb = S[sel].to(dev)                     # K,NP,3 in the s1_reg frame

pr = np.asarray(o3d.io.read_point_cloud(os.path.join(PIN, 'shape_prior_train_finer.ply')).points)
P = torch.tensor(pr, dtype=torch.float32, device=dev)
P = P[torch.randperm(len(P), generator=g)[:1024].to(dev)] if len(P) > 1024 else P
cost = []
with torch.no_grad():
    for h in range(len(G)):
        tgt = (P @ G[h].T)[None].expand(K, -1, -1).contiguous()
        _, _, dd = icp(Sb, tgt, it=20, keep=KEEP); cost.append(dd.median().item())
    cost = np.array(cost); order = np.argsort(cost)
    near = ang(G, Ms1.to(dev)[None].expand_as(G)).cpu().numpy() < float(E('PRIOR_NEAR', 0) or 360)   # symmetry tie-break
    h = int(order[0]) if E('PRIOR_NEAR', '0') == '0' else int(np.where(near)[0][np.argmin(cost[near])])
    print(f'{CAT}: chosen hypothesis cost {cost[h]:.4f} (unconstrained best {cost[order[0]]:.4f})')
    tgt = (P @ G[h].T)[None].expand(K, -1, -1).contiguous()
    Ri, ti, _ = icp(Sb, tgt, it=40, keep=KEEP)                     # Ri s + ti ~ G_h p  ->  s ~ Ri^T (G_h p - ti)
    Rinv = Ri.transpose(1, 2)
    Rm, w = chordal_mean(Rinv)
    b = (-(ti[:, None] @ Ri).squeeze(1) * w[:, None]).sum(0) / w.sum()
    M = Rm @ G[h]                                                   # prior in the s1_reg frame: p' = M p + b
print(f'{CAT}: best hypotheses cost {np.round(cost[order[:4]], 4)}, angles to the best '
      f'{[round(ang(G[order[0]][None], G[j][None]).item(), 1) for j in order[:4]]}, inliers {int(w.sum())}/{K}')
os.makedirs(POUT, exist_ok=True)
for f in os.listdir(PIN):
    src = os.path.join(PIN, f)
    if f.endswith('.ply'):
        q = o3d.io.read_point_cloud(src); pts = np.asarray(q.points) @ M.cpu().numpy().T + b.cpu().numpy()
        q.points = o3d.utility.Vector3dVector(pts); o3d.io.write_point_cloud(os.path.join(POUT, f), q)
    elif os.path.isfile(src):
        shutil.copy(src, os.path.join(POUT, f))
torch.save({'M': M.cpu(), 'b': b.cpu()}, os.path.join(POUT, 'prior_Mb.pt'))
print('saved', POUT)
