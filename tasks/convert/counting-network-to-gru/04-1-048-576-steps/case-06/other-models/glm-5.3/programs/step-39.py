# WHY: Determine what the 16 states mean: perhaps the state encodes which of the
# 4 pairs occurred most recently among {++, +-, -+, --} in a specific priority
# order, or the pair at the previous step plus a countdown. Enumerate transitions
# with state labels as current pair classes.
import numpy as np
z = np.load('/work/pass_1.npz')
S = z['source__state']; X = np.load('/work/probe1.npy')
k,T,_ = S.shape
units = [1,5,9,10,11,14,17,18,22,23,29,35,37,38,40,33]
P = S[:,:,units]
pats, inv = np.unique(P.reshape(-1,16), axis=0, return_inverse=True)
inv = inv.reshape(k,T)
# transitions in terms of pair classes: for each state s and combo c, next state
from collections import defaultdict
tab = defaultdict(dict)
for i in range(k):
    for t in range(1,T):
        tab[inv[i,t-1]][(int(X[i,t,0]),int(X[i,t,1]))] = inv[i,t]
# label states by which current pair they're consistent with:
lab = {}
for s in range(16):
    # states reachable via which combos
    srcs = defaultdict(set)
    for s2 in range(16):
        for c,v in tab[s2].items():
            if v == s: srcs[c].add(s2)
    lab[s] = {c: sorted(srcs[c]) for c in [(1,1),(1,-1),(-1,1),(-1,-1)]}
for s in range(16):
    print(f"state {s}: reachable from (by combo): " + str(lab[s]))
