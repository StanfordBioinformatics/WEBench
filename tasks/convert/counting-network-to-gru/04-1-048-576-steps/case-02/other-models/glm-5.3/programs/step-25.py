# WHY: Tabulate the exact wire-combination values (out0+1 minus P term), h3, h39 grouped by candidate state features (G, F, x01, x10, P) to find their functional form.
import numpy as np
d1 = np.load('/work/pass_1.npz'); d2 = np.load('/work/pass_2.npz')
X1 = np.load('/work/inputs_rand8x512.npy'); X2 = np.load('/work/probeA.npy')
H = np.concatenate([d1['source__state'], d2['source__state'][:,:512,:]], axis=0)
Y = np.concatenate([d1['source__outputs'], d2['source__outputs'][:,:512,:]], axis=0)
X = np.concatenate([X1, X2[:,:512,:]], axis=0)
k,T,n = H.shape
wire_units = [4,5,6,16,22,23,26,28,31,37,40,41,42,44,45,49]
wscale = {4:2,5:.0625,6:1,16:4,22:4,23:.125,26:16,28:4,31:2,37:2,40:.0625,41:.25,42:8,44:2,45:.125,49:2}
q = {j: H[:,:,j]/wscale[j] for j in wire_units}
G = q[26]+q[41]+q[44]; F = q[4]+q[16]+q[22]+q[28]+q[40]+q[41]+q[42]+q[45]
x01 = (X[:,:,0]==X[:,:,1]).astype(float)  # x0==x1
x10 = 1-x01
P = H[:,:,12]/2
out0wire = Y[:,:,0] + 1  # = sum coef*canonical (+P)
out0wire = out0wire - 0  # keep
h3 = H[:,:,3]; h39 = H[:,:,39]
from collections import defaultdict
tbl = defaultdict(list)
for s in range(k):
    for t in range(T):
        key = (int(G[s,t]), int(F[s,t]), int(x01[s,t]), int(P[s,t]))
        tbl[key].append((out0wire[s,t], h3[s,t], h39[s,t]))
print("key (G,F,x01,P) -> n, distinct out0wire, h3, h39")
for key in sorted(tbl):
    vals = np.array(tbl[key])
    print("  %s -> n=%5d  out0wire uniq=%s  h3 uniq=%s  h39 uniq=%s" % (key, len(vals),
        np.unique(np.round(vals[:,0],9))[:6], np.unique(np.round(vals[:,1],9))[:6], np.unique(np.round(vals[:,2],9))[:6]))
