# WHY: Using the exact recurrences derived from the weights, extract from the dump the tuple
# (s,t,p,q) and all trigger/counter values at each step, and test whether (s,t,p,q) determines
# the triggers (A1..A8,B,C) and counters (a, m2', n-increment) uniquely. If so the sign-system
# state is just (p,q) plus counters n, R, S.
import numpy as np
d = np.load('/work/pass_1.npz'); X = np.load('/work/p2.npy')
H = d['source__state']; Y = d['source__outputs']
names = ['c11','c1m','cm1','cmm','alts','altt','ip','ap','rndA','rndB','spkP5','spkM5','altA','rnx2','reg2t','negrun']
def ind(v): return 1.0 if v > 0 else 0.0
# state extraction (0-based unit indices)
tabs = {}
conflicts = 0
for i, nm in enumerate(names):
    T = X.shape[1]
    for t in range(2, T+1):
        h = H[i, t-1]
        s, tt = X[i, t-1, 0], X[i, t-1, 1]
        P, M, Q, N = ind(h[11]), ind(h[4]), ind(h[46]), ind(h[16])
        p = P - M; q = Q - N
        trg = (ind(h[22]), ind(h[23]), ind(h[25]), ind(h[35]), ind(h[31]),
               ind(h[40]), ind(h[17]), ind(h[39]), ind(h[29]), ind(h[45]))
        a = h[12]/16; m2 = h[8]/8; n = h[32]; R = ind(h[1])
        key = (s, tt, p, q)
        val = (trg, a, m2, n, R)
        if key in tabs:
            # compare triggers, a, m2 only (n accumulates)
            if tabs[key][0] != trg or abs(tabs[key][1]-a) > 1e-9 or abs(tabs[key][2]-m2) > 1e-9:
                conflicts += 1
                if conflicts < 15:
                    print("CONFLICT", nm, t, "key", key, "had", tabs[key][0], tabs[key][1], tabs[key][2], "now", trg, a, m2)
        else:
            tabs[key] = (trg, a, m2, n, R)
print("conflicts (trig/a/m2 vs (s,t,p,q)):", conflicts)
# also check y3 against the formula: y3 = 1 + M - P + m2' - a - A7 + A1+A2+A3+A5 - A4 - A8 - A6 - C - 0.5R
err = 0
for i, nm in enumerate(names):
    T = X.shape[1]
    for t in range(1, T+1):
        h = H[i, t-1]
        P, M, Q, N = ind(h[11]), ind(h[4]), ind(h[46]), ind(h[16])
        A1, A2, A3, A4, A5, A6, A7, A8, B, C = (ind(h[22]), ind(h[23]), ind(h[25]), ind(h[35]),
                                                ind(h[31]), ind(h[40]), ind(h[17]), ind(h[39]), ind(h[29]), ind(h[45]))
        a = h[12]/16; m2 = h[8]/8; R = ind(h[1])
        y3f = 1 + M - P + m2 - a - A7 + A1 + A2 + A3 + A5 - A4 - A8 - A6 - C - 0.5*R
        if abs(y3f - Y[i, t-1, 3]) > 1e-9: err += 1
print("y3 formula errors:", err)
# n increment analysis: dn = n(t) - n(t-1) as function of (s,t,p,q)-previous?
inc_tab = {}
bad = 0
for i, nm in enumerate(names):
    T = X.shape[1]
    for t in range(2, T+1):
        h, hp = H[i, t-1], H[i, t-2]
        s, tt = X[i, t-1, 0], X[i, t-1, 1]
        P, M, Q, N = ind(hp[11]), ind(hp[4]), ind(hp[46]), ind(hp[16])
        p = P - M; q = Q - N
        trg = (ind(hp[22]), ind(hp[23]), ind(hp[25]), ind(hp[35]), ind(hp[31]),
               ind(hp[40]), ind(hp[17]), ind(hp[39]), ind(hp[29]), ind(hp[45]))
        a = hp[12]/16; Rp = ind(hp[1])
        dn = h[32] - hp[32]
        key = (s, tt, p, q) + trg + (a, Rp)
        if key in inc_tab and inc_tab[key] != dn:
            bad += 1
            if bad < 10: print("dn conflict", key, inc_tab[key], dn)
        else: inc_tab[key] = dn
print("dn conflicts vs (s,t,p,q,triggers,a,R):", bad)
print("num distinct dn keys:", len(inc_tab))
