# WHY: out0: verify the exact formula by direct substitution: out0 = -1 + (canonical wire sum with known coefficients) + P + 8*h3. Check h3's form and the coefficient of each term by tabulating out0 by (wire, P, h3>0).
import numpy as np
d1 = np.load('/work/pass_1.npz'); d2 = np.load('/work/pass_2.npz')
X1 = np.load('/work/inputs_rand8x512.npy'); X2 = np.load('/work/probeA.npy')
H = np.concatenate([d1['source__state'], d2['source__state'][:,:512,:]], axis=0)
Y = np.concatenate([d1['source__outputs'], d2['source__outputs'][:,:512,:]], axis=0)
X = np.concatenate([X1, X2[:,:512,:]], axis=0)
k,T,n = H.shape
def shift(a):
    out = np.zeros_like(a); out[:,1:] = a[:,:-1]; return out
def tap(arr,d):
    if d==0: return arr
    out = np.zeros_like(arr); out[:,d:] = arr[:,:-d]; return out
pos = np.maximum(X[:,:,2],0); neg = np.maximum(-X[:,:,2],0)
P = H[:,:,12]/2
h3 = H[:,:,3]
wire_sim = np.load('/work/wire_sim.npy')
wnames = ['v4','v5','v6','v16','v22','v23','v26','v28','v31','v37','v40','v41','v42','v44','v45','v49']
# tabulate out0 by (wire, P, whether h3>0, h3 value)
from collections import defaultdict
tb = defaultdict(list)
for s in range(k):
    for t in range(T):
        tb[(wnames[wire_sim[s,t]], int(P[s,t]), round(h3[s,t],9))].append(Y[s,t,0])
print("out0 by (wire, P, h3): distinct h3 values per key")
for key in sorted(tb, key=lambda z:(z[0],z[1])):
    vals = np.array(tb[key])
    print("  %-4s P=%d h3=%-10g n=%5d out0 uniq=%s" % (key[0], key[1], key[2], len(vals), np.unique(np.round(vals,9))[:8]))
