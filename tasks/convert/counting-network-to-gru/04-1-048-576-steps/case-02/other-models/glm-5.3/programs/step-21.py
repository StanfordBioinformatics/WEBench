# WHY: Extract the active wire (one-hot), counter C, pulse P per step from the dumps; build the automaton transition table; and verify my simplified output formulas against the dumped outputs.
import numpy as np
d1 = np.load('/work/pass_1.npz'); d2 = np.load('/work/pass_2.npz')
X1 = np.load('/work/inputs_rand8x512.npy'); X2 = np.load('/work/probeA.npy')
H = np.concatenate([d1['source__state'], d2['source__state'][:,:512,:]], axis=0)
Y = np.concatenate([d1['source__outputs'], d2['source__outputs'][:,:512,:]], axis=0)
X = np.concatenate([X1, X2[:,:512,:]], axis=0)
k,T,n = H.shape
wires = [4,5,6,16,22,23,26,28,31,37,40,41,42,44,45,49]
wscale = {4:2,5:0.0625,6:1,16:4,22:4,23:0.125,26:16,28:4,31:2,37:2,40:0.0625,41:0.25,42:8,44:2,45:0.125,49:2}
wname = {j:'v%d'%j for j in wires}
W_ = np.stack([H[:,:,j]/wscale[j] for j in wires], axis=-1)  # [k,T,16] canonical 0/1
act = [None]*k
Wc = np.zeros((k,T), dtype=int)  # active wire index or -1
for s in range(k):
    for t in range(T):
        on = np.nonzero(np.abs(W_[s,t]-1) < 1e-12)[0]
        Wc[s,t] = on[0] if len(on)==1 else (-1 if len(on)==0 else -2)
print("wire-state counts:", np.unique(Wc, return_counts=True))
# transition table
from collections import defaultdict
tab = defaultdict(set); t1tab = defaultdict(set)
for s in range(k):
    for t in range(1,T):
        key = (Wc[s,t-1], X[s,t,0], X[s,t,1])
        tab[key].add(Wc[s,t])
    t1tab[(X[s,0,0], X[s,0,1])].add(Wc[s,0])
bad = {kk:v for kk,v in tab.items() if len(v)>1}
print("inconsistent transitions:", len(bad))
for kk,v in list(bad.items())[:10]: print("  ", kk, "->", v)
print("t1 map:", {kk:v for kk,v in t1tab.items()})
print("num distinct (prev, x0, x1) keys:", len(tab))
# print full table
print("=== transition table (prevwire, x0, x1) -> next wire ===")
for (pw, a, b), v in sorted(tab.items(), key=lambda z: (z[0][0], z[0][1], z[0][2])):
    if pw >= 0:
        print("  v%-3s (%+.0f,%+.0f) -> %s" % (wname[wires[pw]], a, b, wname[wires[list(v)[0]]] if len(v)==1 and list(v)[0]>=0 else ('NONE' if list(v)==[-1] else v)))
