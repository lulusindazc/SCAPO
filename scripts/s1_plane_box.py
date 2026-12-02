"""PLANE_MODE=box of scripts/s1_plane.py (executed from there)."""
NPL, MINFB, K, MATCH, ROUNDS = int(E('PLANE_NPL', 3)), float(E('PLANE_MINFRACB', 0.08)), int(E('PLANE_K', 6)), float(E('PLANE_MATCH', 15)), int(E('PLANE_ROUNDS', 2))


def faces(p):
    rest = np.ones(len(p), bool); out = []; cen = p.mean(0)
    for _ in range(NPL):
        if rest.sum() < MINFB * len(p) or rest.sum() < 50: break
        n, fr, b, cc = plane(p[rest], rng); fr = b.sum() / len(p)
        if fr < MINFB: break
        n = n if (cen - cc) @ n >= 0 else -n; out.append((n, fr)); ix = np.where(rest)[0]; rest[ix[b]] = False
    return out


def kmeans_dirs(X, k):
    C = [X[0]]
    for _ in range(k - 1): C.append(X[np.argmin(np.max(np.stack([X @ u for u in C], 1), 1))])
    C = np.stack(C)
    for _ in range(20):
        lab = np.argmax(X @ C.T, 1); C = np.stack([unit(X[lab == j].mean(0)) if (lab == j).any() else C[j] for j in range(k)])
    lab = np.argmax(X @ C.T, 1); keep = [j for j in range(k) if (lab == j).mean() >= 0.05]
    return C[keep], np.array([(lab == j).mean() for j in keep])


def wahba(pairs):
    if len(pairs) == 1: return rot_to(*pairs[0][:2])
    B = sum(w * np.outer(u, m) for m, u, w in pairs); U, _, Vt = np.linalg.svd(B)
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]); return U @ D @ Vt


for sp in ('train', 'test'):
    ds = RealDataset(root=ROOT, npoints=1024, split=sp, shape_type=c); lut = {n: i for i, n in enumerate(F[sp]['names'])}
    data[sp] = [(lut[f['name']], faces(np.asarray(f['pc'], dtype=np.float64)), None)
                for f in ds.instance_list if f['name'] in lut]
R = {sp: F[sp]['R'].double().numpy().copy() for sp in ('train', 'test')}; R0 = {sp: R[sp].copy() for sp in R}
for rd in range(ROUNDS):
    X = np.array([R['train'][i] @ n for i, fs, _ in data['train'] for n, _ in fs]); U, wu = kmeans_dirs(X, K)
    print(f'{c} round {rd}: {len(U)} category face directions (fractions {wu.round(2)}), pairwise angles '
          f'{np.round(np.degrees(np.arccos(np.clip(U @ U.T, -1, 1)))[np.triu_indices(len(U), 1)], 0)}')
    for sp in ('train', 'test'):
        nq, nm, chg = 0, [], []
        Rb = R0[sp] if rd == 0 else R[sp]
        for i, fs, _ in data[sp]:
            pairs, used = [], set()
            for n, fr in fs:
                m = Rb[i] @ n; j = int(np.argmax(U @ m)); a_ = np.degrees(np.arccos(np.clip(U[j] @ m, -1, 1)))
                if a_ < MATCH and j not in used: pairs.append((m, U[j], fr)); used.add(j)
            if not pairs: continue
            if len(pairs) >= 2 and min(np.degrees(np.arccos(np.clip(abs(p1[1] @ p2[1]), 0, 1))) for k1, p1 in enumerate(pairs) for p2 in pairs[k1 + 1:]) < 30:
                pairs = [max(pairs, key=lambda q: q[2])]
            Q = wahba(pairs); d = np.degrees(np.arccos(np.clip((np.trace(Q) - 1) / 2, -1, 1)))
            if d <= MAXA: R[sp][i] = Q @ Rb[i]; nq += 1; nm.append(len(pairs)); chg.append(d)
        print(f'{c} {sp} round {rd}: corrected {nq} / {len(data[sp])} (faces matched: 1 {nm.count(1)}, 2 {nm.count(2)}, 3 {nm.count(3)}), '
              f'change median {np.median(chg):.2f} p90 {np.percentile(chg, 90):.2f} deg')
for sp in ('train', 'test'):
    F[sp]['R'] = torch.tensor(R[sp], dtype=F[sp]['R'].dtype)
torch.save(F, fout); print('saved', fout)
