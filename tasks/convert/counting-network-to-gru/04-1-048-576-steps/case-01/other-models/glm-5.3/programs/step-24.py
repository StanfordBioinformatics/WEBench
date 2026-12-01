# WHY: Find the minimal sufficient state: for each conflicting case (same (s,t,p,q) but different next
# state), print the full hidden vector difference to identify which extra unit carries the information.
import numpy as np
d = np.load('/work/pass_1.npz'); X = np.load('/work/p2.npy')
H = d['source__state']; Y = d['source__outputs']
names = ['c11','c1m','cm1','cmm','alts','altt','ip','ap','rndA','rndB','spkP5','spkM5','altA','rnx2','reg2t','negrun']
def ind(v): return 1.0 if v > 0 else 0.0
groups = {}
for i, nm in enumerate(names):
    T = X.shape[1]
    for t in range(2, T+1):
        s, tt = X[i,t-1,0], X[i,t-1,1]
        hp = H[i, t-2]
        P, M, Q, N = ind(hp[11]), ind(hp[4]), ind(hp[46]), ind(hp[16])
        h = H[i, t-1]
        Pp, Mp, Qp, Np = ind(h[11]), ind(h[4]), ind(h[46]), ind(h[16])
        key = (s, tt, P-M, Q-N)
        groups.setdefault(key, []).append((i, t, hp, Pp-Mp, Qp-Np))
# focus on the conflict (1,1,0,0)->(1,0) vs (0,0)
k = (1.0, 1.0, 0.0, 0.0)
cases = groups[k]
print("cases for key", k, ":", len(cases))
for (i, t, hp, pn, qn) in cases:
    if (pn, qn) != (0.0, 0.0):
        print(" special:", names[i], "t=", t, "-> (p',q')=", (pn, qn))
        nz = {int(u): float(hp[u]) for u in np.nonzero(hp)[0]}
        print("   prev h:", nz)
# also check whether q'==1 cases correlate with h12 or h8
print()
print("All (s,t,p,q) groups, next-state sets:")
for kk in sorted(groups, key=lambda z:(z[0],z[1],z[2],z[3])):
    ns = set((c[3], c[4]) for c in groups[kk])
    print(kk, "->", sorted(ns), " n cases:", len(groups[kk]))
