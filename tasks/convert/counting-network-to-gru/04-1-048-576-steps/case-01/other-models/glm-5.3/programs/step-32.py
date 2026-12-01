# WHY: The 1002 conflicts show the missing state variable. Hypothesis: the automaton is driven by the
# PREVIOUS channel-1 (x1) signs — i.e. it counts patterns like (s_{t-1}, x1_{t-1}) vs (s_t, x1_t).
# Extend the key with previous inputs (s_{t-1}, x1_{t-1}) and re-tabulate.
import numpy as np
z = np.load('/work/_public.npz'); W, U, b, V, c = z['W'], z['U'], z['b'], z['V'], z['c']
def run(xs):
    hp = np.zeros(48); out = []
    for (s, t, a) in xs:
        h = np.maximum(W @ hp + U @ np.array([s, t, a]) + b, 0.0)
        out.append(h.copy()); hp = h
    return out
def I(v): return 1.0 if v > 1e-12 else 0.0
rng = np.random.default_rng(7)
tab = {}; bad = 0; badex=[]
for r in range(40):
    xs = [(rng.choice([-1.0,1.0]), rng.choice([-1.0,1.0]), 0.0) for _ in range(150)]
    hs = run(xs)
    for t in range(2, len(xs)+1):
        s, tt = xs[t-1][0], xs[t-1][1]
        sp, tp = xs[t-2][0], xs[t-2][1]
        hp, h = hs[t-2], hs[t-1]
        P,M,Q,N = I(hp[11]), I(hp[4]), I(hp[46]), I(hp[16])
        a, m2, n = hp[12]/16, hp[8]/8, hp[32]
        B, C = I(hp[29]), I(hp[45])
        Pp,Mp,Qp,Np = I(h[11]), I(h[4]), I(h[46]), I(h[16])
        ap, m2p, dn = h[12]/16, h[8]/8, h[32]-hp[32]
        key = (sp, tp, s, tt, P, M, Q, N, a, m2, B, C)
        val = (Pp, Mp, Qp, Np, ap, m2p, dn)
        if key in tab:
            if tab[key] != val:
                bad += 1
                if len(badex)<10: badex.append((key, tab[key], val))
        else: tab[key] = val
print("conflicts:", bad, "keys:", len(tab))
for e in badex: print(e)
# if clean, print the reduced table where P=M=Q=N=a=m2=B=C=0 (initial conditions don't matter)
for k in sorted(tab, key=lambda z:(z[4],z[5],z[6],z[7],z[8],z[9],z[10],z[11],z[0],z[1],z[2],z[3])):
    if k[4:12] == (0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0):
        print("prev(s,t)=", (k[0],k[1]), "cur(s,t)=", (k[2],k[3]), "->", tab[k])
