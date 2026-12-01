# WHY: Verify candidate formulas for h3 and h39 against dumps: tabulate h3 by wire[t-1] and neg[t-8]; h39 by wire[t] and pos[t-7]; check delay chains and register rules exactly.
import numpy as np
d1 = np.load('/work/pass_1.npz'); d2 = np.load('/work/pass_2.npz')
X1 = np.load('/work/inputs_rand8x512.npy'); X2 = np.load('/work/probeA.npy')
H = np.concatenate([d1['source__state'], d2['source__state'][:,:512,:]], axis=0)
Y = np.concatenate([d1['source__outputs'], d2['source__outputs'][:,:512,:]], axis=0)
X = np.concatenate([X1, X2[:,:512,:]], axis=0)
k,T,n = H.shape
wires = [4,5,6,16,22,23,26,28,31,37,40,41,42,44,45,49]
wscale = {4:2,5:.0625,6:1,16:4,22:4,23:.125,26:16,28:4,31:2,37:2,40:.0625,41:.25,42:8,44:2,45:.125,49:2}
# canonical wire index per step
Widx = -np.ones((k,T), dtype=int)
for s in range(k):
    for t in range(T):
        on = [j for j in range(16) if abs(H[s,t,wires[j]]/wscale[wires[j]] - 1) < 1e-12]
        Widx[s,t] = on[0] if len(on)==1 else -1
assert (Widx>=0).all()
pos = np.maximum(X[:,:,2],0); neg = np.maximum(-X[:,:,2],0)
# delay taps: pos[t-d] etc. (dump index t means input t+1; define tap_d[t] = relu(x2[input t+1-d]))
def tap(arr, d):
    out = np.zeros_like(arr)
    if d==0: return arr
    out[:,d:] = arr[:,:-d]
    return out
# h3[t] vs wire[t-1], neg[t-8]  (h3[t] uses h25[t-1] = 8*neg[t-8] where t is dump idx; input index t+1, t-8 -> input t-7)
h3 = H[:,:,3]
n8 = tap(neg, 8)   # neg at input (t+1-8)
print("=== h3 / (0.5*neg8) by wire[t-1] ===")
from collections import defaultdict
tb = defaultdict(list)
for s in range(k):
    for t in range(1,T):
        if n8[s,t] > 0:
            tb[Widx[s,t-1]].append(h3[s,t]/(0.5*n8[s,t]))
for w in sorted(tb):
    v = np.array(tb[w])
    print("  wire v%-3d (unit %2d): n=%4d ratios uniq=%s" % (w, wires[w], len(v), np.unique(np.round(v,6))[:5]))
print("  h3 when n8==0: max =", h3[n8==0].max() if (n8==0).any() else None)
# h39 vs wire[t], pos[t-7]
h39 = H[:,:,39]
p7 = tap(pos, 7)
print("=== h39 by wire[t], grouped by pos7 ranges ===")
tb2 = defaultdict(list)
for s in range(k):
    for t in range(1,T):
        tb2[Widx[s,t]].append((p7[s,t], h39[s,t]))
for w in sorted(tb2):
    arr = np.array(tb2[w])
    nz = arr[arr[:,1]>0]
    print("  wire v%-2d (unit %2d): n=%4d  nonzero=%4d  h39max=%g" % (w, wires[w], len(arr), len(nz), arr[:,1].max() if len(arr) else 0))
    if len(nz):
        # check h39 == 16*pos - c ?
        r = nz[:,1]/nz[:,0]
        print("      h39/pos7 uniq:", np.unique(np.round(r,6))[:6], " pos7 range:", nz[:,0].min(), nz[:,0].max())
