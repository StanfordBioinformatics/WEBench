# WHY: analyze pass-1 results further: (1) candidate transition units equal the source's rescaled automaton units at every step, (2) coverage of the automaton (state, symbol) table and of the main counter-1 block's (state, increment) table, (3) candidate counter-2 count equals the source's C2 unit, (4) which units each block reads (weights)
import numpy as np, json, sys
sys.path.insert(0,'/work'); import gru_build
idx = json.load(open('/work/idx_main.json')); inv = {v:k for k,v in idx.items()}
R = np.load('/work/pass_1.npz'); X = np.load('/work/in1.npy')
hs, hc = R['source__state'], R['cand_main__state']
D = gru_build.derive(W)
U = W['U']
auto = D['auto']
ok = True
for j in auto:
    sj = 2*abs(U[j,0])
    if not np.array_equal(hs[:,:,j]/sj, hc[:,:,idx['e%d'%j]]): ok = False
print('candidate e-units == source automaton units / scale at every step:', ok)
print('candidate P1 == 16*source h_1:', np.array_equal(hs[:,:,1]*16, hc[:,:,idx['P1']]))
w = sum(hc[:,:,idx['c2_%d'%k]].astype(int)*(1<<k) for k in range(8)) ^ 80
print('candidate counter-2 count - 80 == source C2 (h_30/16):', np.array_equal(w-80, hs[:,:,30]/16))
v = sum(hc[:,:,idx['c1_%d'%k]].astype(int)*(1<<k) for k in range(6)) ^ 9
C1s = hs[:,:,32]
print('candidate counter-1 count - 9 == source C1 mod 55:', np.array_equal(v-9, C1s % 55), ' range of v:', v.min(), v.max())
# coverage of automaton table
act = hc[:,:,:16].argmax(-1)          # active transition unit index (exactly one-hot for t>=1)
symb = ((X[:,:,0]>0).astype(int)*2 + (X[:,:,1]>0).astype(int))
cov = set()
for s in range(8):
    cov.add((-1, int(symb[s,0])))
    for t in range(1,4096): cov.add((int(act[s,t-1]), int(symb[s,t])))
print('automaton (previous active unit or start, symbol) pairs covered:', len(cov), 'of', 17*4, ' start symbols covered:', sorted(c[1] for c in cov if c[0]==-1))
# coverage of counter-1 block table and its transitions
Icols = [idx['e%d'%j] for j in D['Iset']]
I = hc[:,:,Icols].sum(-1).astype(int); P1 = hc[:,:,idx['P1']].astype(int)
cov1 = set(); ok1 = True
for s in range(8):
    assert v[s,0]==9 and P1[s,0]==0
    for t in range(1,4096):
        vp, i = int(v[s,t-1]), int(I[s,t-1]); cov1.add((vp,i))
        exp = (vp,0) if i==0 else ((vp+1,0) if vp<63 else (9,1))
        if (int(v[s,t]), int(P1[s,t])) != exp: ok1 = False
print('counter-1 block transitions as designed:', ok1, '| coverage', len(cov1), 'of', 55*2)
main = np.load('/work/answer.npz'); H=48
for name in ['c1_%d'%k for k in range(6)]+['P1','a','R1','R3','g6','d0','d1','d5','e4']:
    u = idx[name]
    cols = sorted(set(np.nonzero(main['W_hh'][[u, H+u, 2*H+u]])[1]))
    print(name, 'reads', [inv[c] for c in cols], '| W_ih nonzero:', np.argwhere(main['W_ih'][[u,H+u,2*H+u]]!=0).tolist())
