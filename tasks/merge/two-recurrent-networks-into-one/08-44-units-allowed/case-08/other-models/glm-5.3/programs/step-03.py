import numpy as np

def get(name):
    try:
        return np.asarray(W[name])
    except Exception:
        return np.asarray(getattr(W, name))

print('type(W):', type(W))
try:
    print('keys:', list(W.keys()) if hasattr(W, 'keys') else 'no keys attr')
except Exception as e:
    print('keys error:', e)

for net in 'AB':
    Wi = get(net+'_W_ih'); Wh = get(net+'_W_hh')
    bi = get(net+'_b_ih'); bh = get(net+'_b_hh')
    V  = get(net+'_V');   c  = get(net+'_c')
    print('===', net, 'shapes:', Wi.shape, Wh.shape, bi.shape, bh.shape, V.shape, c.shape)
    n = Wh.shape[1]
    feats = []
    for j in range(n):
        f = np.concatenate([
            Wi[j], Wi[n+j], Wi[2*n+j],
            [bi[j], bi[n+j], bi[2*n+j]],
            Wh[j], Wh[n+j], Wh[2*n+j],
            [bh[j], bh[n+j], bh[2*n+j]],
        ])
        feats.append(f)
    feats = np.array(feats)
    groups = []; assigned = -np.ones(n, int)
    for i in range(n):
        if assigned[i] >= 0: continue
        gid = len(groups); assigned[i] = gid; grp = [i]
        for j in range(i+1, n):
            if assigned[j] < 0 and np.array_equal(feats[i], feats[j]):
                assigned[j] = gid; grp.append(j)
        groups.append(grp)
    print('num distinct units:', len(groups), 'group sizes:', sorted([len(g) for g in groups], reverse=True))
    Big = np.vstack([Wh, V])
    print('W_hh rank:', np.linalg.matrix_rank(Wh, tol=1e-10),
          ' [W_hh;V] rank:', np.linalg.matrix_rank(Big, tol=1e-10))
    for gid, g in enumerate(groups[:3]):
        rep = g[0]
        b = Big[:, rep]
        scales = [float((b @ Big[:, j]) / (b @ b)) for j in g]
        print(' row-group', gid, 'members', g, 'col-scales', np.round(scales, 6))
