# WHY: Write a builder module that (a) re-derives the source structure from its weights with assertions (weights-only analysis) and (b) writes a GRU by code from my stated design; then build /work/answer.npz.
import numpy as np, textwrap
code = r'''
import numpy as np

def sig(u):
    return (1.0 + np.tanh(u / 2.0)) / 2.0

def analyze(src):
    Wm, U, b, V, c = src['W'], src['U'], src['b'], src['V'], src['c']
    n = Wm.shape[0]
    info = {}
    # ---- automaton units: driven by sign channels x0,x1
    aut = [i for i in range(n) if np.any(U[i, :2] != 0)]
    assert len(aut) == 16
    assert all(U[i, 2] == 0 for i in aut)
    scale = {}
    sym = {}
    for i in aut:
        assert abs(U[i, 0]) == abs(U[i, 1])
        scale[i] = 2 * abs(U[i, 0])
        sym[i] = (int(np.sign(U[i, 0])), int(np.sign(U[i, 1])))
    const = [i for i in range(n) if not np.any(Wm[i]) and not np.any(U[i]) and b[i] != 0]
    assert const == [12], const
    cu = const[0]
    pred = {i: frozenset(j for j in aut if Wm[i, j] != 0) for i in aut}
    groups = {}
    for i in aut:
        groups.setdefault(pred[i], []).append(i)
    assert len(groups) == 4 and all(len(g) == 4 for g in groups.values())
    # predecessor sets partition the 16 units
    allp = sorted(j for p in groups for j in p)
    assert allp == sorted(aut)
    Dpred = None
    for p, g in groups.items():
        assert sorted(sym[i] for i in g) == [(-1, -1), (-1, 1), (1, -1), (1, 1)]
        usesconst = [Wm[i, cu] != 0 for i in g]
        assert all(usesconst) or not any(usesconst)
        for i in g:
            # canonical incoming weight 1 from each predecessor
            for j in p:
                assert Wm[i, j] * scale[j] / scale[i] == 1.0, (i, j)
            others = [j for j in range(n) if Wm[i, j] != 0 and j not in p and j != cu]
            assert others == [], (i, others)
            if usesconst[0]:
                assert b[i] == 0 and Wm[i, cu] * b[cu] / scale[i] == -1.0
            else:
                assert b[i] / scale[i] == -1.0
        if usesconst[0]:
            assert Dpred is None
            Dpred = p
    assert Dpred is not None
    # state of a unit = the group it belongs to (keyed by pred set); next state of unit j = group whose pred contains j
    state_of = {}
    nxt = {}
    names = {}
    # name states: D = initial; others by order of smallest unit index
    plist = sorted([p for p in groups if p != Dpred], key=lambda p: min(groups[p]))
    order = plist + [Dpred]
    for k, p in enumerate(order):
        names[p] = 'ABCD'[k] if p != Dpred else 'D'
    for p, g in groups.items():
        for i in g:
            state_of[i] = names[p]
        for j in p:
            nxt[j] = names[p]
    info.update(aut=aut, scale=scale, sym=sym, pred=pred, groups=groups, Dpred=Dpred, state_of=state_of, nxt=nxt, const=cu)
    # ---- counters
    kacc, kcar, macc, mcar = 41, 32, 16, 8
    assert np.array_equal(Wm[kacc], Wm[kcar]) and b[kacc] == 0 and not np.any(U[kacc]) and not np.any(U[kcar])
    Eset = [j for j in aut if Wm[kacc, j] != 0]
    inc1 = {Wm[kacc, j] * scale[j] for j in Eset}
    assert len(inc1) == 1
    inc1 = inc1.pop()
    assert Wm[kacc, kacc] == 1.0
    N1 = -Wm[kacc, kcar]
    assert N1 == int(N1) and N1 > 1
    N1 = int(N1)
    c1val = N1 * inc1 + b[kcar]           # value of carry unit when count == N1
    assert c1val > 0 and (N1 - 1) * inc1 + b[kcar] == 0   # fires only at count N1
    assert N1 * c1val == N1 * inc1          # reset subtracts exactly N1 counts
    assert sorted(np.nonzero(Wm[kacc])[0].tolist()) == sorted(Eset + [kacc, kcar])
    assert np.array_equal(Wm[macc], Wm[mcar]) and b[macc] == 0 and not np.any(U[macc]) and not np.any(U[mcar])
    assert sorted(np.nonzero(Wm[macc])[0].tolist()) == sorted([macc, mcar, kcar])
    inc2 = Wm[macc, kcar] * c1val
    N2 = -Wm[macc, mcar]
    assert N2 == int(N2)
    N2 = int(N2)
    c2val = N2 * inc2 + b[mcar]
    assert c2val > 0 and (N2 - 1) * inc2 + b[mcar] == 0
    assert N2 * c2val == N2 * inc2 and Wm[macc, macc] == 1.0
    info.update(Eset=Eset, N1=N1, N2=N2, c1val=c1val, c2val=c2val, inc1=inc1, inc2=inc2)
    # ---- analogue path (hard-coded unit roles for this instance, each asserted from the weights)
    def row(i):
        return {int(j): float(Wm[i, j]) for j in np.nonzero(Wm[i])[0]}
    # x2 pos / neg parts
    assert row(34) == {} and U[34].tolist() == [0, 0, 4.0] and b[34] == 0      # 4*relu(x2_t)
    assert row(26) == {} and U[26].tolist() == [0, 0, -8.0] and b[26] == 0     # 8*relu(-x2_t)
    assert row(6) == {34: 0.5} and b[6] == 0     # 2*relu(x2_{t-1})
    assert row(31) == {26: 0.5} and b[31] == 0   # 4*relu(-x2_{t-1})
    assert row(3) == {6: 4.0} and b[3] == 0      # 8*relu(x2_{t-2})
    assert row(2) == {31: 1.0} and b[2] == 0     # 4*relu(-x2_{t-2})
    sc = {34: 4.0, 26: 8.0, 6: 2.0, 31: 4.0, 3: 8.0, 2: 4.0}
    # gated read-out: units 4 (+) and 13 (-): relu(0.5*(gate-1) + 0.5*part(x2_{t-3})), gate = [state_t == D]
    for u_, srcu in ((4, 3), (13, 2)):
        r_ = row(u_)
        assert b[u_] == -0.5 and r_.pop(srcu) * sc[srcu] == 0.5
        assert set(r_) == set(Dpred) and all(r_[j] * scale[j] == 0.5 for j in r_)
    # first-step unit 21: 0.5 at t=1, 0 afterwards
    assert row(21) == {cu: -8.0} and b[21] == 0.5 and b[cu] * 8.0 == 0.5
    # init register: transfer units 7 (-) and 28 (+); holds 27 (-) and 24 (+)
    assert row(7) == {21: 0.5, 26: 0.03125} and b[7] == -0.25      # t=2: 0.25*relu(-x2_1)
    assert row(28) == {21: 4.0, 34: 0.5} and b[28] == -2.0         # t=2: 2*relu(x2_1)
    assert row(27) == {7: 4.0, 21: -2.0, 27: 1.0} and b[27] == 0   # t>=3: relu(-x2_1)
    assert row(24) == {21: -32.0, 24: 1.0, 28: 8.0} and b[24] == 0 # t>=3: 16*relu(x2_1)
    # register 1 (loaded by carry 1): transfers 25 (+), 39 (-); holds 0 (+), 36 (-)
    assert row(25) == {6: 4.0, kcar: 1.0} and b[25] == -8.0 and c1val == 8.0   # 8*C1_{t-1}*relu(x2_{t-2})
    assert row(39) == {31: 2.0, kcar: 1.0} and b[39] == -8.0                   # 8*C1_{t-1}*relu(-x2_{t-2})
    assert row(0) == {0: 1.0, 25: 0.0625, kcar: -0.0625} and b[0] == 0         # holds 0.5*relu(R1)
    assert row(36) == {36: 1.0, 39: 0.5, kcar: -0.5} and b[36] == 0            # holds 4*relu(-R1)
    # register 2 (loaded by carry 2): transfers 30 (+), 19 (-); holds 15 (+), 20 (-)
    assert row(30) == {6: 8.0, mcar: 4.0} and b[30] == -16.0 and c2val == 4.0  # 16*C2_{t-1}*relu(x2_{t-2})
    assert row(19) == {31: 4.0, mcar: 4.0} and b[19] == -16.0                  # 16*C2_{t-1}*relu(-x2_{t-2})
    assert row(15) == {15: 1.0, 30: 0.015625, mcar: -0.0625} and b[15] == 0    # holds 0.25*relu(R2)
    assert row(20) == {20: 1.0, 19: 0.0625, mcar: -0.25} and b[20] == 0        # holds relu(-R2)
    # ---- output coefficients on abstract quantities
    out = {}
    def same(vals):
        vals = [np.asarray(v, dtype=float) for v in vals]
        for v in vals[1:]:
            assert np.array_equal(v, vals[0]), vals
        return vals[0]
    out['P'] = {j: V[:, j] * scale[j] for j in aut}
    out['c1'] = V[:, kcar] * c1val
    out['c2'] = V[:, mcar] * c2val
    out['d2'] = same([V[:, 3] * 8.0, -V[:, 2] * 4.0])
    out['g'] = same([V[:, 4] * 0.5, -V[:, 13] * 0.5])
    out['I'] = same([V[:, 24] * 16.0, V[:, 28] * 2.0, -V[:, 27] * 1.0, -V[:, 7] * 0.25])
    out['R1'] = same([V[:, 0] * 0.5, V[:, 25] * 8.0, -V[:, 36] * 4.0, -V[:, 39] * 8.0])
    out['R2'] = same([V[:, 15] * 0.25, V[:, 30] * 16.0, -V[:, 20] * 1.0, -V[:, 19] * 16.0])
    for u_ in (kacc, macc, cu, 21, 26, 34, 6, 31):
        assert not np.any(V[:, u_]), u_
    used = set(aut) | {kcar, mcar, 3, 2, 4, 13, 24, 28, 27, 7, 0, 25, 36, 39, 15, 30, 20, 19}
    for u_ in range(n):
        if u_ not in used:
            assert not np.any(V[:, u_]), u_
    info['out'] = out
    info['c'] = c.copy()
    return info

IDX = dict(F=16, hK=17, c1=18, hM=19, c2=20, d0=21, d1=22, d2=23, g=24, I=25, R1=26, R2=27)

def build(src, eps=2.0 ** -16, N1=None, N2=None, G=128.0, B=64.0, G1=2.0 ** 17, G2=8192.0, G3=8192.0):
    info = analyze(src)
    if N1 is None: N1 = info['N1']
    if N2 is None: N2 = info['N2']
    H = 45
    R, Z, N = 0, H, 2 * H
    W_ih = np.zeros((3 * H, 3)); W_hh = np.zeros((3 * H, H)); b_ih = np.zeros(3 * H); b_hh = np.zeros(3 * H)
    Vg = np.zeros((4, H)); cg = info['c'].astype(float).copy()
    aut = info['aut']; sym = info['sym']; pred = info['pred']; Dpred = info['Dpred']
    # order automaton units: by state name then symbol
    symorder = [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    autsorted = sorted(aut, key=lambda j: ('ABCD'.index(info['state_of'][j]), symorder.index(sym[j])))
    pidx = {j: k for k, j in enumerate(autsorted)}
    F, hK, c1, hM, c2, d0, d1, d2, g, I, R1, R2 = (IDX[k] for k in ('F', 'hK', 'c1', 'hM', 'c2', 'd0', 'd1', 'd2', 'g', 'I', 'R1', 'R2'))
    # ---- automaton units: 0/1 valued through the reset gate; n = tanh(r*B)
    for j in aut:
        p = pidx[j]
        W_ih[R + p, 0] = G / 2 * sym[j][0]
        W_ih[R + p, 1] = G / 2 * sym[j][1]
        if pred[j] == Dpred:
            # state is D iff no predecessor of A/B/C was active (also true at t=1 where h_0 = 0)
            b_ih[R + p] = -0.5 * G
            for jj in aut:
                if jj not in Dpred:
                    W_hh[R + p, pidx[jj]] = -G
        else:
            b_ih[R + p] = -1.5 * G
            for jj in pred[j]:
                W_hh[R + p, pidx[jj]] = G
        b_ih[Z + p] = -G          # z = 0: always update
        b_hh[N + p] = B           # n = tanh(r * B) in {0, 1}
    PE = [pidx[j] for j in info['Eset']]
    PD = [pidx[j] for j in Dpred]
    # ---- F: 1 at t = 1 only (all automaton units are 0 only in h_0)
    b_ih[R + F] = 0.5 * G
    for j in aut:
        W_hh[R + F, pidx[j]] = -G
    b_ih[Z + F] = -G
    b_hh[N + F] = B
    # ---- counters: value h = 1 - ze^K ; event: z = ze, n = 1 ; hold: z = 1 ; after carry: z = 0, n = tanh(a*event)
    def counter(hc, cc, ev_units, Nmod):
        s0 = float(np.log(Nmod - 1.0))
        ze = sig(s0)
        a = float(np.arctanh(1.0 - ze))
        th = 1.0 - (ze ** (Nmod - 2) + ze ** (Nmod - 1)) / 2.0   # between count Nmod-2 and Nmod-1
        b_ih[R + hc] = G                                   # r = 1
        b_ih[Z + hc] = s0; b_hh[Z + hc] = G
        for e in ev_units: W_hh[Z + hc, e] = -G
        W_hh[Z + hc, cc] = -4 * G
        b_hh[N + hc] = B
        for e in ev_units: W_hh[N + hc, e] = a
        W_hh[N + hc, cc] = -B
        # carry unit: 1 iff count_{t-1} >= Nmod-1 and event_{t-1} and not carry_{t-1}
        W_hh[R + cc, hc] = G1
        b_ih[R + cc] = -G1 * th
        b_hh[R + cc] = -G2
        for e in ev_units: W_hh[R + cc, e] = G2
        W_hh[R + cc, cc] = -G3
        b_ih[Z + cc] = -G
        b_hh[N + cc] = B
        return dict(s0=s0, ze=ze, a=a, th=th)
    k1 = counter(hK, c1, PE, N1)
    k2 = counter(hM, c2, [c1], N2)
    # ---- analogue chain (scale eps, tanh in its linear range)
    b_ih[Z + d0] = -G; W_ih[N + d0, 2] = eps
    b_ih[R + d1] = G; b_ih[Z + d1] = -G; W_hh[N + d1, d0] = 1.0
    b_ih[R + d2] = G; b_ih[Z + d2] = -G; W_hh[N + d2, d1] = 1.0
    b_ih[R + g] = -0.5 * G
    for p in PD: W_hh[R + g, p] = G
    b_ih[Z + g] = -G; W_hh[N + g, d2] = 1.0
    b_ih[R + I] = G; b_ih[Z + I] = 0.5 * G; W_hh[Z + I, F] = -G; W_hh[N + I, d0] = 1.0
    b_ih[R + R1] = G; b_ih[Z + R1] = 0.5 * G; W_hh[Z + R1, c1] = -G; W_hh[N + R1, d1] = 1.0
    b_ih[R + R2] = G; b_ih[Z + R2] = 0.5 * G; W_hh[Z + R2, c2] = -G; W_hh[N + R2, d1] = 1.0
    # ---- read-out
    out = info['out']
    for j in aut:
        Vg[:, pidx[j]] = out['P'][j]
    Vg[:, c1] = out['c1']; Vg[:, c2] = out['c2']
    Vg[:, d2] = out['d2'] / eps; Vg[:, g] = out['g'] / eps; Vg[:, I] = out['I'] / eps
    Vg[:, R1] = out['R1'] / eps; Vg[:, R2] = out['R2'] / eps
    ans = dict(W_ih=W_ih, W_hh=W_hh, b_ih=b_ih, b_hh=b_hh, V=Vg, c=cg)
    meta = dict(info=info, pidx=pidx, autsorted=autsorted, k1=k1, k2=k2, eps=eps, N1=N1, N2=N2)
    return ans, meta
'''
open('/work/build_gru.py', 'w').write(code)
import sys
sys.path.insert(0, '/work')
import build_gru
ans, meta = build_gru.build(W)
info = meta['info']
print("N1, N2:", info['N1'], info['N2'], "c1val, c2val:", info['c1val'], info['c2val'], "inc:", info['inc1'], info['inc2'])
print("automaton units (gru idx: src unit, state, symbol, next, scale, in E):")
for j in meta['autsorted']:
    print(meta['pidx'][j], j, info['state_of'][j], info['sym'][j], '->', info['nxt'][j], info['scale'][j], j in info['Eset'], "outcoef", info['out']['P'][j])
for k in ('c1', 'c2', 'd2', 'g', 'I', 'R1', 'R2'):
    print(k, info['out'][k])
print("counter params", meta['k1'], meta['k2'])
for k, v in ans.items():
    print(k, v.shape, v.dtype, float(np.abs(v).max()))
np.savez('/work/answer.npz', **ans)
