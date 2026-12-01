# WHY: write the GRU builder (design-by-construction from the weights-derived automaton table and constants) and save candidate files; no network is run here
import numpy as np, json, textwrap
code = r'''
import numpy as np
def derive(Wd):
    Wm, U, b, V, c = Wd['W'], Wd['U'], Wd['b'], Wd['V'], Wd['c']
    auto = [i for i in range(48) if U[i,0]!=0]
    s = {i: 2*abs(U[i,0]) for i in auto}
    sym = {i: (int(np.sign(U[i,0])), int(np.sign(U[i,1]))) for i in auto}
    inset = {i: tuple(sorted(j for j in auto if Wm[i,j]!=0)) for i in auto}
    for i in auto:
        for j in inset[i]:
            assert Wm[i,j]*s[j]/s[i]==1.0
    groups = {}
    for i in auto: groups.setdefault(inset[i], []).append(i)
    assert len(groups)==4 and all(len(v)==4 for v in groups.values())
    # initial group: the one whose units have zero bias (bias supplied by const unit 21)
    init = [k for k,v in groups.items() if all(b[i]==0 for i in v)]
    assert len(init)==1
    for k,v in groups.items():
        for i in v:
            if k==init[0]:
                assert b[i]==0 and Wm[i,21]*4/s[i]==-1.0
            else:
                assert b[i]/s[i]==-1.0 and Wm[i,21]==0
        assert sorted(sym[i] for i in v)==[(-1,-1),(-1,1),(1,-1),(1,1)]
    # every auto unit feeds exactly one group
    target = {}
    for i in auto:
        t = [k for k in groups if i in k]
        assert len(t)==1
        target[i] = t[0]
    Iset = [j for j in auto if Wm[32,j]!=0]
    for j in Iset: assert Wm[32,j]*s[j]==1.0 and Wm[1,j]*s[j]*16==1.0
    Gset = [j for j in auto if Wm[13,j]!=0]
    assert Gset==[j for j in auto if Wm[2,j]!=0]
    for j in Gset: assert Wm[13,j]*s[j]/8==1.0 and Wm[2,j]*s[j]/8==1.0
    f = {j: V[3,j]*s[j] for j in auto}
    return dict(auto=auto, sym=sym, inset=inset, groups=groups, init=init[0], target=target, Iset=Iset, Gset=Gset, f=f)

def build(Wd, preset1=9, nb1=6, preset2=80, nb2=8, eps=2.0**-16, KS=200.0, KN=50.0):
    D = derive(Wd)
    auto = D['auto']
    H = 48
    idx = {}
    for k,i in enumerate(auto): idx['e%d'%i] = k
    idx['a'] = 16
    for k in range(nb1): idx['c1_%d'%k] = 17+k
    idx['P1'] = 17+nb1
    base = 18+nb1
    for k in range(nb2): idx['c2_%d'%k] = base+k
    idx['P2'] = base+nb2
    base = base+nb2+1
    for k in range(6): idx['d%d'%k] = base+k
    idx['g6'] = base+6; idx['R1'] = base+7; idx['R2'] = base+8; idx['R3'] = base+9
    assert base+10 <= H, base+10
    Wir = np.zeros((H,3)); Wiz = np.zeros((H,3)); Win = np.zeros((H,3))
    Whr = np.zeros((H,H)); Whz = np.zeros((H,H)); Whn = np.zeros((H,H))
    bir = np.zeros(H); biz = np.zeros(H); bin_ = np.zeros(H)
    bhr = np.zeros(H); bhz = np.zeros(H); bhn = np.zeros(H)
    def lin(pairs=(), const=0.0):
        v = np.zeros(H)
        for name, coef in pairs: v[idx[name]] += coef
        return [v, float(const)]
    def add(a, b, sa=1.0, sb=1.0):
        return [sa*a[0]+sb*b[0], sa*a[1]+sb*b[1]]
    def set_z(i, form, scale=1.0):
        Whz[i] = scale*form[0]; bhz[i] = scale*form[1]
    def set_r(i, form, scale=1.0):
        Whr[i] = scale*form[0]; bhr[i] = scale*form[1]
    def set_nh(i, form, scale=1.0):
        Whn[i] = scale*form[0]; bhn[i] = scale*form[1]
    ZERO = lin((), -0.5)   # use with scale KS -> pre-activation -KS/2 (gate exactly 0)
    ONE = lin((), 0.5)     # gate exactly 1
    # ---- automaton: 16 transition units e(q, sigma) in {0,1}
    initgrp = D['init']
    noninit_inputs = sorted(set(j for k in D['groups'] if k!=initgrp for j in k))
    for k, units in D['groups'].items():
        if k==initgrp:
            S = lin([('e%d'%j, -1.0) for j in noninit_inputs], 1.0)   # initial state = no unit feeding the other groups is on
        else:
            S = lin([('e%d'%j, 1.0) for j in k], 0.0)
        for i in units:
            u = idx['e%d'%i]
            a, b_ = D['sym'][i]
            set_z(u, ZERO, KS)
            Wir[u,0] = (KS/2)*a; Wir[u,1] = (KS/2)*b_; bhr[u] = -(KS/2)   # +KS/2 iff symbol matches, else <= -KS/2
            set_nh(u, S, KN)
    allE = lin([('e%d'%j, 1.0) for j in auto], 0.0)
    INC1 = lin([('e%d'%j, 1.0) for j in D['Iset']], 0.0)
    G = lin([('e%d'%j, 1.0) for j in D['Gset']], 0.0)
    # ---- first-step indicator a(t) = [t == 1]
    u = idx['a']
    set_z(u, ZERO, KS)
    set_r(u, add(lin((), 0.5), allE, 1.0, -1.0), KS)
    bhn[u] = KN
    # ---- counters
    def counter(prefix, nb, preset, INC, pname):
        p = [(preset>>k)&1 for k in range(nb)]
        bits = []
        for k in range(nb):
            if p[k]==0: bits.append(lin([('%s_%d'%(prefix,k), 1.0)], 0.0))
            else: bits.append(lin([('%s_%d'%(prefix,k), -1.0)], 1.0))
        for k in range(nb):
            u = idx['%s_%d'%(prefix,k)]
            L = [INC[0].copy(), INC[1]]
            for j in range(k): L = add(L, bits[j])
            if p[k]==0:
                score = L; theta = k+0.5
            else:
                Hh = lin((), 0.0)
                for j in range(k, nb): Hh = add(Hh, bits[j])
                w = nb+1-k
                score = add(L, Hh, float(w), -1.0)
                theta = w*(k+1) - (nb-1-k) - 0.5
            # z = 0 (toggle) iff score >= theta+0.5 ; z = 1 (hold) iff score <= theta-0.5
            set_z(u, add(lin((), theta), score, 1.0, -1.0), KS)
            # r = 1 iff unit currently 0 ; n = tanh(KN*r) -> toggled value
            set_r(u, lin([('%s_%d'%(prefix,k), -1.0)], 0.5), KS)
            bhn[u] = KN
        # pulse unit: fires iff INC and all bits 1
        u = idx[pname]
        tot = [INC[0].copy(), INC[1]]
        for j in range(nb): tot = add(tot, bits[j])
        set_z(u, ZERO, KS)
        set_r(u, add(tot, lin((), -(nb+0.5))), KS)
        bhn[u] = KN
    counter('c1', nb1, preset1, INC1, 'P1')
    counter('c2', nb2, preset2, lin([('P1',1.0)],0.0), 'P2')
    # ---- analog part
    u = idx['d0']; set_z(u, ZERO, KS); Win[u,2] = eps
    for k in range(1,6):
        u = idx['d%d'%k]; set_z(u, ZERO, KS); set_r(u, ONE, KS); Whn[u, idx['d%d'%(k-1)]] = 1.0
    u = idx['g6']; set_z(u, ZERO, KS); set_r(u, add(G, lin((), -0.5)), KS); Whn[u, idx['d5']] = 1.0
    u = idx['R1']; set_z(u, lin([('P1',-1.0)], 0.5), KS); set_r(u, ONE, KS); Whn[u, idx['d4']] = 1.0
    u = idx['R2']; set_z(u, lin([('P2',-1.0)], 0.5), KS); set_r(u, ONE, KS); Whn[u, idx['d0']] = 1.0
    u = idx['R3']; set_z(u, lin([('a',-1.0)], 0.5), KS); set_r(u, ONE, KS); Whn[u, idx['d0']] = 1.0
    # ---- read-out
    Vo = np.zeros((4,H)); co = np.array([0.5, -0.5, -0.5, 1.0])
    Vo[0, idx['g6']] = 1.5/eps; Vo[0, idx['R2']] = 2.0/eps; Vo[0, idx['P2']] = 0.5
    Vo[1, idx['d5']] = 2.0/eps; Vo[1, idx['g6']] = -2.0/eps; Vo[1, idx['R2']] = 0.5/eps; Vo[1, idx['P2']] = -1.0; Vo[1, idx['R3']] = 2.0/eps
    Vo[2, idx['P1']] = -2.0
    Vo[3, idx['P1']] = -0.5; Vo[3, idx['R1']] = 1.0/eps
    for j in auto: Vo[3, idx['e%d'%j]] = D['f'][j]
    W_ih = np.vstack([Wir, Wiz, Win]); W_hh = np.vstack([Whr, Whz, Whn])
    b_ih = np.concatenate([bir, biz, bin_]); b_hh = np.concatenate([bhr, bhz, bhn])
    out = dict(W_ih=W_ih.astype(np.float64), W_hh=W_hh.astype(np.float64), b_ih=b_ih.astype(np.float64), b_hh=b_hh.astype(np.float64), V=Vo.astype(np.float64), c=co.astype(np.float64))
    return out, idx, D
'''
open('/work/gru_build.py','w').write(code)
import sys; sys.path.insert(0,'/work')
import importlib, gru_build
out, idx, D = gru_build.build(W)
print('groups (in-set -> units):')
for k,v in D['groups'].items(): print('  ', k, '->', v, '(INITIAL)' if k==D['init'] else '')
print('Iset', D['Iset']); print('Gset', D['Gset']); print('f', D['f'])
print('transition table (unit: group-of-origin symbol -> target group in-set):')
gname = {}
for k in D['groups']:
    gname[k] = 'ABCD'[len(gname)]
for k,v in D['groups'].items():
    for i in v: print('   e%d: %s %s -> %s'%(i, gname[k], D['sym'][i], gname[D['target'][i]]))
for k,v in out.items(): print(k, v.shape, v.dtype, 'max|.|=', np.abs(v).max(), 'finite', np.isfinite(v).all())
np.savez('/work/cand_main.npz', **out)
np.savez('/work/answer.npz', **out)
json.dump(idx, open('/work/idx_main.json','w'))
print(idx)
