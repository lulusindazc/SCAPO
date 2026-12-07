import math
import torch


def _normal(X):
    if len(X) < 20:
        return None
    _, s, Vt = torch.linalg.svd(X - X.mean(0), full_matrices=False)
    return Vt[2] if (s[2] < 0.15 * s[1] and s[1] > 0.3 * s[0]) else None


def plane_axis(pred):
    X = pred['xyz_frame']
    seg = pred['pc_seg'].argmax(-1)
    SD = pred['part_direction']
    B, J = SD.shape[0], SD.shape[1]
    order = [0, 1, 0, 2] if J == 2 else [0, 1]
    cmin = math.cos(math.radians(20))
    with torch.no_grad():
        new = SD.clone()
        for b in range(B):
            nb = _normal(X[b][seg[b] == 0])
            if nb is None:
                continue
            for j in range(J):
                nm = _normal(X[b][seg[b] == order[2 * j + 1]])
                if nm is None or abs(float(nb @ nm)) > cmin:
                    continue
                a = torch.linalg.cross(nb, nm)
                na = a.norm()
                if na < 1e-6:
                    continue
                a = a / na
                nd = SD[b, j].norm()
                dn = SD[b, j] / nd
                if (a @ dn) < 0:
                    a = -a
                if math.degrees(math.acos(float((a @ dn).clamp(-1, 1)))) > 30:
                    continue
                new[b, j] = a * nd
    pred['part_direction'] = new
    return pred
