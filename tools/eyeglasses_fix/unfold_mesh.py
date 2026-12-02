"""Unfold the temples of Shape2Motion eyeglasses object 9 (test split).

The released mesh MDV02/eyeglasses/9/summary.obj is modelled with its temples FOLDED (about 87 deg from open; the other 15
eyeglasses meshes are open within -5..+14 deg), while the generator treats angle 0 as the rest state. So the released test poses
of object 9 fold the temples through the frame. This script writes a copy of the category in which object 9's temple vertices
(those not shared with the frame) are rotated about their hinges (center / direction from motion_attributes.json) to open;
every other object is linked unchanged.

Usage (from the repository root): python tools/eyeglasses_fix/unfold_mesh.py <MDV02 root> <output MDV02-style root>
  --measure: re-measure the unfold angles from the mesh (sampled points; about -87.1 deg) instead of the angles used for the
  reported results (-87.12 / -87.104 deg for the two temples; fitted to the mesh used there, which they match to 1e-6).
The regenerated split (regen_test.py) then has the same poses as the one of the reported results; the sampled points differ
(the area-weighted sampling reacts to 1e-6 vertex changes), so it is statistically equivalent, not identical."""
import argparse, importlib.util, json, os, shutil
import numpy as np
from scipy.spatial.transform import Rotation as R

here = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location('du', os.path.join(here, '..', '..', 'SPConvNets', 'datasets', 'data_utils.py'))
du = importlib.util.module_from_spec(spec); spec.loader.exec_module(du)
USED = {1: -87.1200057303, 2: -87.1040143544}                     # deg, part index -> unfold angle of the reported results


def measure(f, s, ch, fn, P, p2s):
    """signed angle (deg) about the hinge that turns temple s to point backwards (away from the lens side of the frame)"""
    fr = P[p2s == 0]; frc = fr.mean(0); width = np.linalg.eigh((fr - frc).T @ (fr - frc))[1][:, -1]
    c = ch[fn[s]]; cen, ax = np.array(c['center']), np.array(c['direction']); ax = ax / np.linalg.norm(ax)
    v = P[p2s == s].mean(0) - cen; v = v - (v @ ax) * ax; v /= np.linalg.norm(v)
    back = np.cross(ax, width); back -= (back @ ax) * ax; back /= np.linalg.norm(back)
    if np.sign(((fr - cen) @ back).mean()) > 0: back = -back
    return np.degrees(np.arctan2(np.cross(v, back) @ ax, v @ back))


ap = argparse.ArgumentParser(); ap.add_argument('src'); ap.add_argument('dst'); ap.add_argument('--measure', action='store_true')
a = ap.parse_args()
src, dst = os.path.join(a.src, 'eyeglasses'), os.path.join(a.dst, 'eyeglasses'); os.makedirs(dst, exist_ok=True)
for o in os.listdir(src):
    if o != '9' and not os.path.exists(os.path.join(dst, o)): os.symlink(os.path.abspath(os.path.join(src, o)), os.path.join(dst, o))
f, g = os.path.join(src, '9'), os.path.join(dst, '9'); os.makedirs(g, exist_ok=True)
for n in ('fn_idx_to_fn_name.npy', 'motion_attributes.json', 'sfs_idx_to_dof_name_idx.npy'): shutil.copy(os.path.join(f, n), g)
V, T = du.load_vertices_triangles(os.path.join(f, 'summary.obj')); V, T = np.asarray(V), np.asarray(T)
t2s, _ = du.load_triangles_to_seg_idx(os.path.join(f, 'sfs_idx_to_dof_name_idx.npy')); t2s = np.asarray(t2s)
fn = np.load(os.path.join(f, 'fn_idx_to_fn_name.npy'), allow_pickle=True).item()
ch = {c['dof_name']: c for c in json.load(open(os.path.join(f, 'motion_attributes.json')))['children']}
if a.measure:
    np.random.seed(0); P, p2s, _ = du.sample_pts_from_mesh(V, T, t2s, npoints=8192); P, p2s = np.asarray(P), np.asarray(p2s)
vseg = {s: set(np.unique(T[t2s == s]).tolist()) for s in (0, 1, 2)}; newV = V.copy()
for s in (1, 2):
    alpha = measure(f, s, ch, fn, P, p2s) if a.measure else USED[s]
    c = ch[fn[s]]; cen, ax = np.array(c['center']), np.array(c['direction']); ax = ax / np.linalg.norm(ax)
    idx = np.array(sorted(vseg[s] - vseg[0]))
    newV[idx] = (V[idx] - cen) @ R.from_rotvec(ax * np.radians(alpha)).as_matrix().T + cen
    print(f'object 9 part {s} ({fn[s]}): rotated {len(idx)} vertices by {alpha:+.4f} deg about the hinge')
k, out = 0, []
for line in open(os.path.join(f, 'summary.obj')):
    if line.startswith('v '): x = newV[k]; out.append(f'v {x[0]:.6f} {x[1]:.6f} {x[2]:.6f}\n'); k += 1
    else: out.append(line)
assert k == len(V); open(os.path.join(g, 'summary.obj'), 'w').writelines(out); print('wrote', os.path.join(g, 'summary.obj'))
