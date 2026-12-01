# WHY: Verify h39 formula: candidate = 16*relu(s4(t-1) + pos(t-7) - 1). Tabulate against dump per wire[t-1].
import numpy as np
d1 = np.load('/work/pass_1.npz'); d2 = np.load('/work/pass_2.npz')
X1 = np.load('/work/inputs_rand8x512.npy'); X2 = np.load('/work/probeA.npy')
H = np.concatenate([d1['source__state'], d2['source__state'][:,:512,:]], axis=0)
X = np.concatenate([X1, X2[:,:512,:]], axis=0)
k,T,n = H.shape
wires = [4,5,6,16,22,23,26,28,31,37,40,41,42,44,45,49]
wscale = {4:2,5:.0625,6:1,16:4,22:4,23:.125,26:16,28:4,31:2,37:2,40:.0625,41:.25,42:8,44:2,45:.125,49:2}
s4map = {4:2,5:.03125,6:1,16:4,22:4,23:0,26:0,28:4,31:0,37:2,40:.0625,41:.25,42:8,44:0,45:.125,49:2}
Widx = -np.ones((k,T), dtype=int)
for s in range(k):
    for t in range(T):
        on = [j for j in range(16) if abs(H[s,t,wires[j]]/wscale[wires[j]] - 1) < 1e-12]
        Widx[s,t] = on[0] if len(on)==1 else -1
assert (Widx>=0).all()
pos = np.maximum(X[:,:,2],0)
def tap(arr, d):
    out = np.zeros_like(arr); out[:,d:] = arr[:,:-d]; return out
s4 = np.zeros((k,T))
for j,u in enumerate(wires): s4 += s4map[u]*H[:,:,u]/wscale[u]
h39 = H[:,:,39]
# candidate: h39[t] = 16*relu(s4[t-1] + pos[t-7] - 1)
cand = 16*np.maximum(s4 + tap(pos,7) - 1, 0)
cand_shift = np.zeros_like(cand); cand_shift[:,1:] = cand[:,:-1]
err = np.abs(h39 - cand_shift).max()
print("h39 = 16 relu(s4[t-1]+pos[t-7]-1): max err =", err)
if err > 1e-9:
    # try without shift or with other constants
    for K in [16]:
        for cst in [-1,-2,-4,0]:
            for d in [6,7,8]:
                c = K*np.maximum(s4 + tap(pos,d) - (-cst), 0)
                cs = np.zeros_like(c); cs[:,1:] = c[:,:-1]
                e = np.abs(h39-cs).max()
                print("  K=%g cst=%g d=%d err=%g" % (K, cst, d, e))
    # alternative: h39 = 16*relu(1 + h18[t-1] - 1) = h18? or relu(h18[t-1]+...)
    h18 = H[:,:,18]
    print("h39 vs h18 shifted:", np.abs(h39 - np.concatenate([np.zeros((k,1)),h18[:,:-1]],axis=1)).max())
    print("h39 vs 16*relu(h18/16...)":) if False else None
    # maybe h39[t] = relu(h18[t-1] + s4 stuff - 16)?
    for cst in [0,1,16]:
        c = np.maximum(np.concatenate([np.zeros((k,1)),h18[:,:-1]],axis=1) + 16*(s4-1), 0)
        print("  alt err cst=%g: %g" % (cst, np.abs(h39-c).max()))
