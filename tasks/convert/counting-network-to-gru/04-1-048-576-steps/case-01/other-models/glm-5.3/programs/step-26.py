# WHY: Identify the extra state distinguishing (1,1,0,0)->(1,0) vs (0,0). Candidate: q side had a
# pending "-1" that persists via unit 17 (4*h17 term). Compare full previous-state vectors for the
# two sub-populations, restricted to sign-related units (excluding counters n, registers, delay).
import numpy as np
d = np.load('/work/pass_1.npz'); X = np.load('/work/p2.npy')
H = d['source__state']; Y = d['source__outputs']
names = ['c11','c1m','cm1','cmm','alts','altt','ip','ap','rndA','rndB','spkP5','spkM5','altA','rnx2','reg2t','negrun']
def ind(v): return 1.0 if v > 0 else 0.0
sig = [1,4,8,11,12,16,17,22,23,25,29,31,32,35,39,40,45,46,47,30,26,33,14,15]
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
for key in [(1.0,1.0,0.0,0.0), (-1.0,1.0,0.0,0.0), (-1.0,-1.0,0.0,0.0), (1.0,-1.0,0.0,0.0)]:
    print("="*20, key)
    seen = {}
    for (i, t, hp, pn, qn) in groups[key]:
        vec = tuple(1.0 if hp[u] > 0 else 0.0 for u in sig)
        seen.setdefault((pn, qn, vec), 0)
        seen[(pn, qn, vec)] += 1
    for k in sorted(seen):
        print(" (p',q')=", k[0], k[1], "prev-sig-vector:", k[2], "count", seen[k])
