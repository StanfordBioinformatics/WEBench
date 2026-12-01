# WHY: inc_t = f(s_{t-1}, combo_t). Extract the exact table from data and verify
# the counter and pulse laws completely.
import numpy as np
z = np.load('/work/pass_1.npz')
S = z['source__state']; X = np.load('/work/probe1.npy')
units = [1,5,9,10,11,14,17,18,22,23,29,33,35,37,38,40]
cnt = S[:,:,41]/8.0
from collections import defaultdict
tab = {}
for i in range(S.shape[0]):
    for t in range(1, S.shape[1]):
        hot = [u for u in units if S[i,t-1,u] > 0]; hot=hot[0] if hot else None
        combo = (int(X[i,t,0]), int(X[i,t,1]))
        c0, c1 = cnt[i,t-1], cnt[i,t]
        wrap = S[i,t-1,32] > 0
        inc = (c1-c0) if not wrap else c1
        key = (hot, combo)
        if key in tab:
            assert tab[key]==inc, (key, tab[key], inc)
        else: tab[key]=inc
# fill in missing entries using the transition table (algebraic) then verify
# the transition table computed earlier:
# next state s_t = T[group(s_{t-1}), combo]; inc = 0 iff s_t in inc0
inc0 = {5,9,11,14,35,37}  # states with stuff=0
grp = {1:'A',10:'A',22:'A',23:'A', 5:'B',9:'B',14:'B',35:'B', 17:'C',18:'C',29:'C',33:'C', 11:'D',37:'D',38:'D',40:'D'}
T = {('A',(1,1)):22, ('A',(1,-1)):37, ('A',(-1,1)):33, ('A',(-1,-1)):18,
     ('B',(1,1)):23, ('B',(1,-1)):17, ('B',(-1,1)):9,  ('B',(-1,-1)):1,
     ('C',(1,1)):14, ('C',(1,-1)):5,  ('C',(-1,1)):38, ('C',(-1,-1)):35,
     ('D',(1,1)):29, ('D',(1,-1)):11, ('D',(-1,1)):10, ('D',(-1,-1)):40}
bad=0; miss=0
for i in range(S.shape[0]):
    for t in range(1, S.shape[1]):
        hot = [u for u in units if S[i,t-1,u] > 0]; hot=hot[0] if hot else None
        if hot is None: continue
        combo = (int(X[i,t,0]), int(X[i,t,1]))
        ns = T[(grp[hot], combo)]
        exp_inc = 0.0 if ns in inc0 else 1.0
        c0, c1 = cnt[i,t-1], cnt[i,t]
        wrap = S[i,t-1,32]>0
        inc = (c1-c0) if not wrap else c1
        if inc != exp_inc: bad+=1
        exp_c = exp_inc if c0==85 else c0+exp_inc
        if c1 != exp_c: bad+=1
        pulse_exp = 1.0 if (c0!=85 and c0+exp_inc==85) else 0.0
        if (S[i,t,32]>0) != (pulse_exp>0): bad+=1
        # also verify next state matches T
        nhot = [u for u in units if S[i,t,u] > 0]; nhot=nhot[0] if nhot else None
        if nhot != ns: bad+=1
print("total mismatches (inc, counter, pulse, transition):", bad, "of", S.shape[0]*(S.shape[1]-1))
print("table entries observed:", len(tab))
