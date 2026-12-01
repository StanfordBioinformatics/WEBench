# WHY: Check that the FSM state at time t is exactly determined by (class of pair at
# t-1, class of pair at t), i.e., a 2-step memory; extract the increment table.
import numpy as np
z = np.load('/work/pass_1.npz')
S = z['source__state']; X = np.load('/work/probe1.npy')
k,T,_ = S.shape
units = [1,5,9,10,11,16,17,18,22,23,29,33,35,37,38,40]
units = [1,5,9,10,11,14,17,18,22,23,29,33,35,37,38,40]
P = S[:,:,units]
pats, inv = np.unique(P.reshape(-1,16), axis=0, return_inverse=True)
inv = inv.reshape(k,T)
cls = lambda a,b: {(1,1):0,(1,-1):1,(-1,1):2,(-1,-1):3}[(a,b)]
ok = True; mapping = {}
for i in range(k):
    for t in range(1,T):
        key = (cls(int(X[i,t-1,0]),int(X[i,t-1,1])), cls(int(X[i,t,0]),int(X[i,t,1])))
        if key in mapping:
            if mapping[key] != inv[i,t]: ok=False; print("clash", key, mapping[key], inv[i,t]); break
        else: mapping[key] = inv[i,t]
    if not ok: break
print("state == f(prev class, cur class):", ok, "entries:", len(mapping))
for key in sorted(mapping): print(key, "->", mapping[key])
