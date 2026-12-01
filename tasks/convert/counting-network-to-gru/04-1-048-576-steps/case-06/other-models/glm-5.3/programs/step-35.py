# WHY: Enumerate distinct FSM unit patterns, compute the counter increment term,
# and determine the exact counter dynamics including wrap.
import numpy as np
z = np.load('/work/pass_1.npz')
S = z['source__state']; X = np.load('/work/probe1.npy')
k,T,_ = S.shape
units = [1,5,9,10,11,14,17,18,22,23,29,33,35,37,38,40]
P = S[:,:,units]   # [k,T,16]
pats, inv = np.unique(P.reshape(-1,16), axis=0, return_inverse=True)
print("distinct FSM patterns:", len(pats))
for i,p in enumerate(pats):
    print(f"pat{i}:", p.tolist())
inv = inv.reshape(k,T)
cnt = S[:,:,41]/8.0
pulse = S[:,:,32]/8.0
# increment: stuff = 128u1+u10+16u17+u18+32u22+u23/2+u29+64u33
stuff = 128*S[:,:,1]+S[:,:,10]+16*S[:,:,17]+S[:,:,18]+32*S[:,:,22]+S[:,:,23]/2+S[:,:,29]+64*S[:,:,33]
print("stuff values:", np.unique(np.round(stuff,9)))
# correlate (pattern at t-1, combo at t) with increment
from collections import defaultdict
tab = defaultdict(set)
for i in range(k):
    for t in range(1,T):
        key = (inv[i,t-1], int(X[i,t,0]), int(X[i,t,1]))
        inc = cnt[i,t]-cnt[i,t-1]
        if pulse[i,t-1] > 0: inc = cnt[i,t] - 1  # wrapped
        tab[key].add(round(inc,6))
for key in sorted(tab):
    print(key, "->incs", tab[key])
