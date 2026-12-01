# WHY: The 64-entry table shows inc = 1 iff s_{t-1} in groups A∪C (units 1,10,17,18,22,23,29,33),
# independent of the combo. Verify inc, counter, and pulse laws with this rule.
import numpy as np
z = np.load('/work/pass_1.npz')
S = z['source__state']; X = np.load('/work/probe1.npy')
units = [1,5,9,10,11,14,17,18,22,23,29,33,35,37,38,40]
grp = {1:'A',10:'A',22:'A',23:'A', 5:'B',9:'B',14:'B',35:'B', 17:'C',18:'C',29:'C',33:'C', 11:'D',37:'D',38:'D',40:'D'}
inc1_groups = {'A','C'}
cnt = S[:,:,41]/8.0
bad_inc=bad_c=bad_p=0
for i in range(S.shape[0]):
    for t in range(1, S.shape[1]):
        hot = [u for u in units if S[i,t-1,u] > 0]; hot=hot[0] if hot else None
        exp_inc = 1.0 if grp[hot] in inc1_groups else 0.0
        c0, c1 = cnt[i,t-1], cnt[i,t]
        wrap = S[i,t-1,32]>0
        inc = (c1-c0) if not wrap else c1
        if inc != exp_inc: bad_inc+=1
        exp_c = exp_inc if c0==85 else c0+exp_inc
        if c1 != exp_c: bad_c+=1
        if (S[i,t,32]>0) != (exp_c==85): bad_p+=1
print(f"inc: {bad_inc}, counter: {bad_c}, pulse: {bad_p} mismatches of {S.shape[0]*(S.shape[1]-1)}")
# distribution of counter values and pulse spacing
i=4; c=0; wraps=[]
for t in range(S.shape[1]):
    hot=[u for u in units if S[i,t,u]>0]; hot=hot[0] if hot else None
    exp_inc = 1.0 if grp[hot] in inc1_groups else 0.0
    c = exp_inc if c==85 else c+exp_inc
    if c==85: wraps.append(t+1)
print("wrap steps (seq4, first 10):", wraps[:10], "count:", len(wraps))
