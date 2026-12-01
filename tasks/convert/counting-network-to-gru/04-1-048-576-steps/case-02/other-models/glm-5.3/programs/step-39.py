# WHY: Determine C's exact recurrence from the dump (C increments only on certain wires), and find the true start-state map.
import numpy as np
d1 = np.load('/work/pass_1.npz'); d2 = np.load('/work/pass_2.npz')
X1 = np.load('/work/inputs_rand8x512.npy'); X2 = np.load('/work/probeA.npy')
H = np.concatenate([d1['source__state'], d2['source__state'][:,:512,:]], axis=0)
X = np.concatenate([X1, X2[:,:512,:]], axis=0)
k,T,n = H.shape
wire_units = [4,5,6,16,22,23,26,28,31,37,40,41,42,44,45,49]
wscale = {4:2,5:.0625,6:1,16:4,22:4,23:.125,26:16,28:4,31:2,37:2,40:.0625,41:.25,42:8,44:2,45:.125,49:2}
wnames = ['v4','v5','v6','v16','v22','v23','v26','v28','v31','v37','v40','v41','v42','v44','v45','v49']
actual = np.zeros((k,T), dtype=int)
for s in range(k):
    for t in range(T):
        on = [j for j in range(16) if abs(H[s,t,wire_units[j]]/wscale[wire_units[j]] - 1) < 1e-12]
        actual[s,t] = on[0]
C = H[:,:,33]/0.0625; P = H[:,:,12]/2
# per-step delta of C grouped by wire[t]
from collections import defaultdict
tb = defaultdict(list)
for s in range(k):
    for t in range(1,T):
        d = C[s,t] - C[s,t-1] + 139*P[s,t-1]
        tb[actual[s,t]].append(d)
print("delta C (+139*P[t-1]) by wire[t]:")
for w in sorted(tb):
    v = np.array(tb[w]); u,c = np.unique(v, return_counts=True)
    print("  %-4s: %s" % (wnames[w], dict(zip(u,c))))
# delta grouped by wire[t-1]
tb2 = defaultdict(list)
for s in range(k):
    for t in range(1,T):
        d = C[s,t] - C[s,t-1] + 139*P[s,t-1]
        tb2[actual[s,t-1]].append(d)
print("delta C by wire[t-1]:")
for w in sorted(tb2):
    v = np.array(tb2[w]); u,c = np.unique(v, return_counts=True)
    print("  %-4s: %s" % (wnames[w], dict(zip(u,c))))
# start states
print("start wire by (x0,x1):")
st = defaultdict(set)
for s in range(k):
    a = '+' if X[s,0,0]>0 else '-'; b = '+' if X[s,0,1]>0 else '-'
    st[(a+b)].add(wnames[actual[s,0]])
print(dict(st))
# also examine P pulses: relation to C
ts = np.argwhere(P>0)
print("P>0 count:", len(ts), "C at pulse-1:", np.unique(C[ts[:,0],np.maximum(ts[:,1]-1,0)]))
print("m at pulse (wire):", [wnames[actual[s,t]] for s,t in ts[:20]])
