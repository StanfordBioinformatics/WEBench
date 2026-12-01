# WHY: Test whether the state depends on the current pair and whether a specific
# past event (like "the first pair") occurred since start. Check consistency of
# mapping (first pair, current pair) -> state and (state, current pair) transitions.
import numpy as np
z = np.load('/work/pass_1.npz')
S = z.length if False else np.load('/work/pass_1.npz')['source__state']
X = np.load('/work/probe1.npy')
k,T,_ = S.shape
units = [1,5,9,10,11,14,17,18,22,23,29,33,35,37,38,40]
P = S[:,:,units]
pats, inv = np.unique(P.reshape(-1,16), axis=0, return_inverse=True)
inv = inv.reshape(k,T)
cls = lambda a,b: {(1,1):0,(1,-1):1,(-1,1):2,(-1,-1):3}[(a,b)]
C = np.array([[cls(int(X[i,t,0]),int(X[i,t,1])) for t in range(T)] for i in range(k)])
# hypothesis: state determined by (C_t, "was there a C=1 (+,-) pair at some time <= t")
mapping = {}; ok = True
for i in range(k):
    seen_reset = False
    for t in range(T):
        if t>0 and C[i,t-1]==1: pass
        # count events
        if any(C[i,tt]==1 for tt in range(t+1)): seen_reset = True
        key = (C[i,t], seen_reset)
        if key in mapping:
            if mapping[key] != inv[i,t]: ok=False; break
        else: mapping[key] = inv[i,t]
    if not ok: break
print("hypothesis (C_t, has-there-been-a-'10'?):", ok, mapping if ok else "")
