# WHY: analyze EXECUTE pass 2 (variants): check the counter-2 block's observed transition table and coverage, P2 timing relative to the returned P1 pulses, R2 sample-and-hold values and gates, and the y0/y1 differences against the source outputs of pass 1
import numpy as np, json
idx = json.load(open('/work/idx_main.json'))
R1p = np.load('/work/pass_1.npz'); R2p = np.load('/work/pass_2.npz')
X = np.load('/work/in1.npy')
ys = R1p['source__outputs']
eps = 2.0**-16
Wd = W
import sys; sys.path.insert(0,'/work'); import gru_build
D = gru_build.derive(Wd)
Icols = [idx['e%d'%j] for j in D['Iset']]
for name, m in (('varA',5),('varB',3)):
    h = R2p[name+'__state']; y = R2p[name+'__outputs']; z = R2p[name+'__update_gate']
    dig = [v for k,v in idx.items() if k.startswith('e') or k.startswith('c1_') or k.startswith('c2_') or k in ('a','P1','P2')]
    assert np.all((h[:,:,dig]==0)|(h[:,:,dig]==1))
    P1 = h[:,:,idx['P1']]; P2 = h[:,:,idx['P2']]
    w = sum(h[:,:,idx['c2_%d'%k]].astype(int)*(1<<k) for k in range(8)) ^ 80
    cover = set(); ok_tab = True
    for s in range(8):
        assert w[s,0]==80 and P2[s,0]==0 and P1[s,0]==0
        for t in range(1,4096):
            wp, p = int(w[s,t-1]), int(P1[s,t-1])
            cover.add((wp,p))
            if p==0: exp = (wp, 0)
            else: exp = (wp+1, 0) if wp<255 else (80, 1)
            if (int(w[s,t]), int(P2[s,t])) != exp: ok_tab = False
    full = set((a,b) for a in range(80,256) for b in (0,1))
    print(name, 'counter-2 block transitions all as designed:', ok_tab, '| coverage', len(cover & full), 'of', len(full), '| states outside 80..255:', len(cover-full))
    # counter-1 variant sanity: P1 fires on every m-th increment
    I = h[:,:,Icols].sum(-1)
    N = np.concatenate([np.zeros((8,1)), np.cumsum(I,axis=1)[:,:-1]],axis=1)   # N(t) = sum_{s<t} I(s)
    Iprev = np.concatenate([np.zeros((8,1)), I[:,:-1]],axis=1)
    expP1 = ((N % m)==0) & (N>0) & (Iprev==1)
    print('   P1 == [every %d-th increment]:'%m, np.array_equal(expP1, P1==1), ' pulses per seq', P1.sum(1).astype(int), ' P2 per seq', P2.sum(1).astype(int))
    # P2 timing vs P1 pulse count; R2 values; outputs
    maxR2 = 0; maxy0 = 0; maxy1 = 0; okz = True; okP2 = True
    for s in range(8):
        pt = np.nonzero(P1[s]==1)[0]            # 0-based index i <-> time t=i+1
        exp_p2_idx = pt[175::176] + 1
        exp_p2_idx = exp_p2_idx[exp_p2_idx < 4096]
        got = np.nonzero(P2[s]==1)[0]
        if not np.array_equal(got, exp_p2_idx): okP2 = False
        R2exp = np.zeros(4096); cur = 0.0; P2exp = np.zeros(4096)
        for i in range(4096):
            if i>0 and P2[s,i-1]==1: cur = X[s,i-1,2]
            R2exp[i] = cur
        zexp = np.ones(4096); zexp[1:] = np.where(P2[s,:-1]==1, 0.0, 1.0)
        if not np.array_equal(z[s,:,idx['R2']], zexp): okz = False
        maxR2 = max(maxR2, np.abs(h[s,:,idx['R2']]/eps - R2exp).max())
        maxy0 = max(maxy0, np.abs(y[s,:,0] - (ys[s,:,0] + 2*R2exp + 0.5*P2[s])).max())
        maxy1 = max(maxy1, np.abs(y[s,:,1] - (ys[s,:,1] + 0.5*R2exp - P2[s])).max())
    print('   P2 exactly one step after every 176th P1:', okP2, '| R2 update gate exactly as designed:', okz)
    print('   max |R2/eps - x2(t_P2)| =', maxR2, '| max |y0 - (y0_src + 2 R2 + 0.5 P2)| =', maxy0, '| max |y1 - (y1_src + 0.5 R2 - P2)| =', maxy1)
