# WHY: Extract the exact automaton transition from the dump: for each step, previous state (p,q)
# (indicators 11,4,46,16 at t-1), current signs (s,t), and the new indicators (p',q'). Tabulate
# (s, x1, p_prev, q_prev) -> (p', q') and verify it is a deterministic function.
import numpy as np
d = np.load('/work/pass_1.npz'); X = np.load('/work/p2.npy')
H = d['source__state']; Y = d['source__outputs']
names = ['c11','c1m','cm1','cmm','alts','altt','ip','ap','rndA','rndB','spkP5','spkM5','altA','rnx2','reg2t','negrun']
def ind(v): return 1.0 if v > 0 else 0.0
tab = {}
bad = 0
for i, nm in enumerate(names):
    T = X.shape[1]
    for t in range(2, T+1):
        s, tt = X[i,t-1,0], X[i,t-1,1]
        hp = H[i, t-2]
        P, M, Q, N = ind(hp[11]), ind(hp[4]), ind(hp[46]), ind(hp[16])
        h = H[i, t-1]
        Pp, Mp, Qp, Np = ind(h[11]), ind(h[4]), ind(h[46]), ind(h[16])
        key = (s, tt, P-M, Q-N)
        val = (Pp-Mp, Qp-Np)
        if key in tab:
            if tab[key] != val:
                bad += 1
                if bad <= 20: print("CONFLICT", nm, t, key, tab[key], val)
        else:
            tab[key] = val
print("transition conflicts:", bad, "distinct states seen:", len(tab))
for k in sorted(tab, key=lambda z:(z[0],z[1],z[2],z[3])):
    print(k, "->", tab[k])
