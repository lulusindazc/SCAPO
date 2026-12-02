"""Test-time base-part re-registration of the test frames with a trained Stage 2.
Usage: BR_OUT=<frames.pt> [BR_LABELS=<train labels.pt>] [BR_K=8 BR_IT=3] python scripts/s2_basereg.py train <Stage-2 args> --resume-path <ckpt> --s1_rot <frames>"""
import os, sys
import numpy as np, torch
sys.path.insert(0, os.getcwd()); sys.path.append(os.path.join(os.getcwd(), 'vgtk')); sys.path.insert(0, os.path.join(os.getcwd(), 'scripts'))
import SPConvNets.trainer_stage2 as T2
from SPConvNets.options import opt
from pseudo_joint import icp

E = os.environ.get
tr = T2.Trainer(opt); m = tr.model.eval(); dev = opt.device
IT, K, NB, NP, KEEP = int(E('BR_IT', 3)), int(E('BR_K', 8)), int(E('BR_BANK', 256)), int(E('BR_NP', 384)), float(E('BR_KEEP', 0.8))
REAL = opt.equi_settings.dataset_type == 'Real'
PSL = torch.load(E('BR_LABELS')) if E('BR_LABELS') else None


def train_labels(d):   # (B,N) train labels and the base label: pseudo labels (label-free) or the dataset labels (real SJ protocol)
    if PSL is not None:
        return torch.stack([PSL[n].long() for n in d['name']]), 0
    return d['label'].long(), (1 if REAL else 0)
src = opt.model.s1_rot; F = torch.load(src)
g = torch.Generator().manual_seed(0)


def sample(x, n):   # (k,3) -> (n,3) with replacement
    return x[torch.randint(len(x), (n,), generator=g)]


def tchamfer(a, b, keep=KEEP):   # (P,n,3),(P,m,3) -> (P,)
    d = torch.cdist(a, b); da = d.min(-1)[0].sort(-1)[0]; db = d.min(-2)[0].sort(-1)[0]
    return da[:, :int(keep * da.shape[1])].mean(-1) + db[:, :int(keep * db.shape[1])].mean(-1)


def so3(Mx):
    U, _, Vt = torch.linalg.svd(Mx); d = torch.sign(torch.det(U @ Vt))
    return U @ torch.diag(torch.stack([torch.ones_like(d), torch.ones_like(d), d])) @ Vt


def ang(A, B):
    return torch.rad2deg(torch.acos((((A @ B.transpose(-1, -2)).diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1)))


def frame(sp, names):
    R, t = T2.s1_rot_lookup(m.opt, names, sp); return R.float(), t.float().reshape(len(names), 3)


# bank: train base parts (labels; real data: label 1 = base, 0 = noise) in the train canonical frames
bank = []
loader_tr = torch.utils.data.DataLoader(tr.dataset.dataset, batch_size=opt.test_batch_size, shuffle=False, num_workers=4)
for d in loader_tr:
    names = list(d['name']); R, t = frame('train', names); pc = d['pc'].float(); lab, base = train_labels(d)
    for i in range(len(names)):
        S = (pc[i] - t[i]) @ R[i].T; msk = lab[i] == base
        if msk.sum() >= 30: bank.append(sample(S[msk], NP))
sel = torch.randperm(len(bank), generator=g)[:NB]
bank = torch.stack(bank)[sel].to(dev)
print(f'{opt.equi_settings.shape_type}: bank of {len(bank)} train base parts ({NP} points)', flush=True)


tab = {n: i for i, n in enumerate(F['test']['names'])}
R0_all, t0_all, R1_all, t1_all, nacc = [], [], [], [], 0
with torch.no_grad():
    for d in tr.dataset_test:
        pc = d['pc'].to(dev).permute(0, 2, 1); names = list(d['name']); B, N = len(names), pc.shape[-1]; P = d['pose_segs'].shape[1]
        R, t = frame('test', names); R0_all.append(R.clone()); t0_all.append(t.clone())
        X = d['pc'].float()                                                          # (B,N,3) data frame
        for it in range(IT):
            tl = T2.s1_rot_lookup(m.opt, names, 'test')[1]
            m.s1_rot_cur = (R.clone(), t.reshape(tl.shape).clone())
            o = m.forward_test_n(pc, seg_label=torch.zeros(B, N, dtype=torch.long, device=dev), pose_label=torch.zeros(B, P, 4, 4, device=dev),
                                 joint_label=torch.zeros(B, max(P - 1, 1), 6, device=dev))
            pred = o['pc_seg'].argmax(-1).cpu()                                      # (B,N): 0 = base
            for i in range(B):
                msk = pred[i] == 0
                if msk.sum() < 30: continue
                S = ((X[i] - t[i]) @ R[i].T)[msk]; s = sample(S, NP).to(dev)
                c0 = tchamfer(s[None].expand(len(bank), -1, -1), bank); nn = c0.topk(K, largest=False)[1]
                Ri, ti, _ = icp(s[None].expand(K, -1, -1).contiguous(), bank[nn].contiguous())     # bank ~ s Ri^T + ti
                Rm = so3(Ri.mean(0)).cpu(); tm = ti.mean(0).cpu()
                s2 = (s.cpu() @ Rm.T + tm).to(dev)
                c1 = tchamfer(s2[None].expand(K, -1, -1), bank[nn])
                if c1.mean() < c0[nn].mean():
                    Rn = Rm @ R[i]; t[i] = t[i] - Rn.T @ tm; R[i] = Rn; nacc += 1
        R1_all.append(R); t1_all.append(t)
        for i, n in enumerate(names):
            F['test']['R'][tab[n]] = R[i].to(F['test']['R'].dtype); F['test']['t'][tab[n]] = t[i].reshape(F['test']['t'][tab[n]].shape).to(F['test']['t'].dtype)
        print(f'batch {len(R1_all)} done', flush=True)
R0, t0, R1, t1 = map(torch.cat, (R0_all, t0_all, R1_all, t1_all))
print(f'{opt.equi_settings.shape_type}: refined {len(R1)} test frames by base-part registration ({IT} iterations, K {K}); '
      f'accepted updates {nacc}; mean rotation change {ang(R0, R1).mean():.2f} deg', flush=True)
out = E('BR_OUT', src.replace('.pt', '_br.pt'))
torch.save(F, out); print('saved', out)
