# Part probabilities of a trained Stage 2 on the training scans (used by scripts/self_train.sh). Output (env DUMP_OUT):
# {scan name: float16 (npoints, P)}.
import sys, os, torch
sys.path.insert(0, os.getcwd()); sys.path.append(os.path.join(os.getcwd(), 'vgtk'))
import SPConvNets.trainer_stage2 as T2
from SPConvNets.options import opt
assert getattr(opt.model, 's1_rot', ''), 'pass the run --s1_rot frames'
tr = T2.Trainer(opt); m = tr.model.eval()
dl = torch.utils.data.DataLoader(tr.dataset.dataset, batch_size=opt.test_batch_size, shuffle=False, num_workers=opt.num_thread)
out = {}
with torch.no_grad():
    for d in dl:
        pc = d['pc'].to(opt.device); B, N = pc.shape[0], pc.shape[1]; Pp = d['pose_segs'].shape[1]
        m.s1_rot_cur = T2.s1_rot_lookup(m.opt, d['name'], 'train')
        o = m.forward_test_n(pc.permute(0, 2, 1), seg_label=torch.zeros(B, N, dtype=torch.long, device=opt.device),
                             pose_label=torch.zeros(B, Pp, 4, 4, device=opt.device),
                             joint_label=torch.zeros(B, max(Pp - 1, 1), 6, device=opt.device))
        pr = o['pc_seg'].float()
        for b, nm in enumerate(d['name']): out[nm] = pr[b].half().cpu()
torch.save(out, os.environ['DUMP_OUT'])
print('instances', len(out), 'saved', os.environ['DUMP_OUT'])
