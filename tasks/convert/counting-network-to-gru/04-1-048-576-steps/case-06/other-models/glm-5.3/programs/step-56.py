# WHY: Some steps have NO hot FSM unit (all 16 zero) - a 17th state. Check its
# transition behavior and inc value, then re-verify everything.
import numpy as np
z = np.load('/work/pass_1.npz')
S = z['source__state']; X = np.load('/work/probe1.npy')
units = [1,5,9,10,11,14,17,18,22,23,29,33,35,37,38,40]
cnt = S[:,:,41]/8.0
# find all-zero steps and what follows
from collections import defaultdict
zero_next = defaultdict(set); zero_inc = set()
for i in range(S.shape[0]):
    for t in range(S.shape[1]-1):
        hot = [u for u in units if S[i,t,u] > 0]
        if not hot:
            combo = (int(X[i,t+1,0]), int(X[i,t+1,1]))
            nhot = [u for u in units if S[i,t+1,u] > 0]
            zero_next[combo].add(nhot[0] if nhot else None)
            c0, c1 = cnt[i,t], cnt[i,t+1]
            wrap = S[i,t,32]>0
            zero_inc.add((c1-c0) if not wrap else c1)
print("from all-zero state: next by combo:", dict(zero_next), "incs:", zero_inc)
# how often is the state all-zero?
nzero = sum(1 for i in range(S.shape[0]) for t in range(S.shape[1]) if not [u for u in units if S[i,t,u]>0])
print("all-zero steps:", nzero, "of", S.size//42)
