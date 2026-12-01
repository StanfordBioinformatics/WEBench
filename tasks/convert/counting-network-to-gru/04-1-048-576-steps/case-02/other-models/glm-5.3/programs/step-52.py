# WHY: Extract exact per-wire out0 constants (out0 depends only on the canonical wire and P): tabulate out0 by (wire, P) only.
import numpy as np
d1 = np.load('/work/pass_1.npz'); d2 = np.load('/work/pass_2.npz')
H = np.concatenate([d1['source__state'], d2['source__state'][:,:512,:]], axis=0)
Y = np.concatenate([d1['source__outputs'], d2['source__outputs'][:,:512,:]], axis=0)
wire_sim = np.load('/work/wire_sim.npy')
P = H[:,:,12]/2
wnames = ['v4','v5','v6','v16','v22','v23','v26','v28','v31','v37','v40','v41','v42','v44','v45','v49']
k,T = wire_sim.shape
from collections import defaultdict
tb = defaultdict(set)
for s in range(k):
    for t in range(T):
        tb[(wnames[wire_sim[s,t]], int(P[s,t]))].add(round(Y[s,t,0],9))
print("out0 by (wire, P):")
for key in sorted(tb):
    print("  %-4s P=%d -> %s" % (key[0], key[1], sorted(tb[key])))
