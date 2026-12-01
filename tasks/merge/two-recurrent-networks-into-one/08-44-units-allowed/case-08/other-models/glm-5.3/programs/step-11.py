# WHY: cluster each source's 64 hidden units by identical parameter rows to test for duplicated units
import numpy as np

for net in 'AB':
    Wi = np.asarray(W[net+'_W_ih']); Wh = np.asarray(W[net+'_W_hh'])
    bi = np.asarray(W[net+'_b_ih']); bh = np.asarray(W[net+'_b_hh'])
    V  = np.asarray(W[net+'_V']);   c  = np.asarray(W[net+'_c'])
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
    print('num distinct units:', len(groups),
          'group sizes:', sorted([len(g) for g in groups], reverse=True))
    Big = np.vstack([Wh, V])
    print('W_hh rank:', np.linalg.matrix_rank(Wh, tol=1e-10),
          ' [W_hh;V] rank:', np.linalg.matrix_rank(Big, tol=1e-10))
    for gid, g in enumerate(groups[:3]):
        rep = g[0]
        b = Big[:, rep]
        scales = [float((b @ Big[:, j]) / (b @ b)) for j in g]
        print(' row-group', gid, 'members', g, 'col-scales', np.round(scales, 6))
