# WHY: Analyze the automaton's transition table from the simulator traces: define previous-state
# quantities (P,M,Q,N,a,m2,B,C,n at t-1), current signs (s,x1), and the resulting new indicators
# (P',M',Q',N',a',m2',A1..A8,B',C',dn). Tabulate deterministic dependence.
import numpy as np
z = np.load('/work/_public.npz'); W, U, b, V, c = z['W'], z['U'], z['b'], z['V'], z['c']
def run(xs):
    hp = np.zeros(48); out = []
    for (s, t, a) in xs:
        x = np.array([s, t, a])
        h = np.maximum(W @ hp + U @ x + b, 0.0)
        out.append(h.copy()); hp = h
    return out
def I(v): return 1.0 if v > 1e-12 else 0.0
rng = np.random.default_rng(7)
seqs = []
for r in range(30):
    signs = [(rng.choice([-1.0,1.0]), rng.choice([-1.0,1.0]), 0.0) for _ in range(120)]
    seqs.append(signs)
tab = {}
bad = []
for xs in seqs:
    hs = run(xs)
    for t in range(2, len(xs)+1):
        s, tt = xs[t-1][0], xs[t-1][1]
        hp, h = hs[t-2], hs[t-1]
        P,M,Q,N = I(hp[11]), I(hp[4]), I(hp[46]), I(hp[16])
        a, m2, n = hp[12]/16, hp[8]/8, hp[32]
        B, C = I(hp[29]), I(hp[45])
        A = (I(h[22]), I(h[23]), I(h[25]), I(h[35]), I(h[31]), I(h[40]), I(h[17]), I(h[39]))
        Pp,Mp,Qp,Np = I(h[11]), I(h[4]), I(h[46]), I(h[16])
        ap, m2p, np_, dn = h[12]/16, h[8]/8, h[32], h[32]-hp[32]
        key = (s, tt, P, M, Q, N, a, m2, B, C)
        val = (Pp, Mp, Qp, Np, ap, m2p, dn) 
        if key in tab:
            if tab[key] != val:
                bad.append((key, tab[key], val))
        else:
            tab[key] = val
print("conflicts:", len(bad))
for bb in bad[:12]: print(bb)
print("num keys:", len(tab))
for k in sorted(tab, key=lambda z: (z[2],z[3],z[0],z[1],z[4],z[5],z[6],z[7],z[8],z[9])):
    print(k, "->", tab[k])
