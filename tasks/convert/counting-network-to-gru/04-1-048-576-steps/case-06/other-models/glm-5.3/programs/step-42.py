# WHY: Find the minimal history length m such that the FSM state at t is determined
# by the last m sign pairs; the FSM is then a simple finite automaton we can
# implement exactly in the GRU.
import numpy as np
z = np.load('/work/pass_1.npz')
S = z['source__state']; X = np.load('/work/probe1.npy')
k,T,_ = S.shape
units = [1,5,9,10,11,14,17,18,22,23,29,33,35,37,38,40]
P = S[:,:,units]
pats, inv = np.unique(P.reshape(-1,16), axis=0, return_inverse=True)
inv = inv.reshape(k,T)
cls = lambda a,b: {(1,1):0,(1,-1):1,(-1,1):2,(-1,-1):3}[(a,b)]
C = np.array([[cls(int(X[i,t,0]),int(X[i,t,1])) for t in range(T)] for i in range(k)])
ok_m = None
for m in (1,2,3,4,5,6):
    mapping = {}; ok = True
    for i in range(k):
        for t in range(m-1, T):
            key = tuple(C[i,t-m+1:t+1].tolist())
            if key in mapping:
                if mapping[key] != inv[i,t]: ok=False; break
            else: mapping[key] = inv[i,t]
        if not ok: break
    print(f"m={m}: consistent={ok}, #keys={len(mapping)}")
    if ok: ok_m = m; break
