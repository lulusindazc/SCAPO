"""Regenerate the eyeglasses test split from (unfolded) Shape2Motion meshes with OP-Align's own generator (motion_gen.py), using
the settings of the released files: rot_factor 0.5, 100 articulations per object, full clouds, random global rotation, seed 0.
Usage: OPALIGN_ROOT=<OP-Align checkout> python tools/eyeglasses_fix/regen_test.py <MDV02-style root> <out .../pc/full/eyeglasses> [seed]"""
import os, random, sys, types
here = os.path.dirname(os.path.abspath(__file__))
op = os.environ.get('OPALIGN_ROOT') or sys.exit('set OPALIGN_ROOT to an OP-Align checkout (github.com/YC-Che/OP-Align)')
sys.path[:0] = [here, op, os.path.join(op, 'vgtk')]
import numpy as np, torch
from motion_gen import MotionDataset
root, out = sys.argv[1], sys.argv[2]; seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
np.random.seed(seed); random.seed(seed); torch.manual_seed(seed)
eq = types.SimpleNamespace(rot_factor=0.5, pre_compute_delta=0, use_multi_sample=1, n_samples=100, partial=0, est_normals=0,
                           add_normal_noise=0, rot_anchors=0)
args = types.SimpleNamespace(equi_settings=eq, model=types.SimpleNamespace(kanchor=60))
ds = MotionDataset(root=root, npoints=1024, split='test', nmask=3, shape_type='eyeglasses', args=args, global_rot=1)
print('test shapes', ds.shape_idxes, 'items', len(ds), flush=True)
os.makedirs(os.path.join(out, 'test'), exist_ok=True)
for i in range(len(ds)):
    d = ds[i]; torch.save(d, os.path.join(out, 'test', f'{int(d["idx"])}.pt'))
print('done', out)
