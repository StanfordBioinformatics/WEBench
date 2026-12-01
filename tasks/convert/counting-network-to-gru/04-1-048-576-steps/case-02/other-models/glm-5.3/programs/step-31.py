# WHY: Verify h39 formula candidates against the dump.
import numpy as np
d1 = np.load('/work/pass_1.npz'); d2 = np.load('/work/pass_2.npz')
X1 = np.load('/work/inputs_rand8x512.npy'); X2 = np.load('/work/probeA.npy')
H = np.concatenate([d1['source__state'], d2['source__state'][:,:512,:]], axis=0)
X = np.concatenate([X1, X2[:,:512,:]], axis=0)
k,T,n = H.shape
wires = [4,5,6,16,22,23,26,28,31,37,40,41,42,44,45,49]
wscale = {4:2,5:.0625,6:1,16:4,22:4,23:.125,26:16,28:4,31:2,37:2,40:.0625,41:.25,42:8,44:2,45:.125,49:2}
s4map = {4:2,5:.03125,6:1,16:4,22:4,23:0,26:0,28:4,31:0,37:2,40:.0625,41:.25,42:8,44:0,45:.125,49:2}
s4 = np.zeros((k,T))
for u in wires: s4 += s4map[u]*H[:,:,u]/wscale[u]
pos = np.maximum(X[:,:,2],0)
def tap(arr,d):
    out = np.zeros_like(arr); out[:,d:] = arr[:,:-d]; return out
h39 = H[:,:,39]; h18 = H[:,:,18]
def shift(a, d=1):
    out = np.zeros_like(a); out[:,d:] = a[:,:-d]; return out
best = None
for K in [1,16]:
    for cst in [0,1,2,4,8,16]:
        for d in [5,6,7,8]:
            cand = K*np.maximum(s4 + tap(pos,d) - cst, 0)
            e = np.abs(h39 - cand).max()
            if best is None or e < best[0]: best = (e, K, cst, d)
            if e < 1e-9: print("EXACT: K=%g cst=%g d=%d" % (K,cst,d))
print("best s4-form:", best)
cands = {
 "h18 shifted": shift(h18),
 "16*relu(h18/16-1+s4)": None,
}
e = np.abs(h39 - shift(h18)).max(); print("h39 = h18[t-1]? err:", e)
# try: h39 = relu(1 + h18[t-1]*16 + ...)? print correlations
print("corr h39 vs shift(h18):", np.corrcoef(h39.ravel(), shift(h18).ravel())[0,1])
print("h39 sample seq0 t=1..20:", H[0,:20,39])
print("h18 sample seq0 t=1..20:", H[0,:20,18])
print("s4 sample seq0 t=1..20:", s4[0,:20])
print("pos7 sample seq0:", tap(pos,7)[0,:20])
