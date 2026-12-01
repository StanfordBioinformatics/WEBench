# WHY: The per-unit table showed inc=0 for u5,u9,u11,u14,u35,u37,u38,u40 (I missed
# u38,u40). Re-verify inc, counter, pulse, and transition laws with inc0 correct.
import numpy as np
z = np.load('/work/pass_1.npz')
S = z['source__state']; X = np.load('/work/probe1.npy')
units = [1,5,9,10,11,14,17,18,22,23,29,33,35,37,38,40]
grp = {1:'A',10:'A',22:'A',23:'A', 5:'B',9:'B',14:'B',35:'B', 17:'C',18:'C',29:'C',33:'C', 11:'D',37:'D',38:'D',40:'D'}
T = {('A',(1,1)):22, ('A',(1,-1)):37, ('A',(-1,1)):33, ('A',(-1,-1)):18,
     ('B',(1,1)):23, ('B',(1,-1)):17, ('B',(-1,1)):9,  ('B',(-1,-1)):1,
     ('C',(1,1)):14, ('C',(1,-1)):5,  ('C',(-1,1)):38, ('C',(-1,-1)):35,
     ('D',(1,1)):29, ('D',(1,-1)):11, ('D',(-1,1)):10, ('D',(-1,-1)):40}
inc0 = {5,9,11,14,35,37,38,40}
cnt = S[:,:,41]/8.0
bad_inc=bad_c=bad_p=bad_t=0
for i in range(S.shape[0]):
    for t in range(1, S.shape[1]):
        hot = [u for u in units if S[i,t-1,u] > 0]; hot=hot[0] if hot else None
        combo = (int(X[i,t,0]), int(X[i,t,1]))
        ns = T[(grp[hot], combo)]
        exp_inc = 0.0 if ns in inc0 else 1.0
        c0, c1 = cnt[i,t-1], cnt[i,t]
        wrap = S[i,t-1,32]>0
        inc = (c1-c0) if not wrap else c1
        if inc != exp_inc: bad_inc+=1
        exp_c = exp_inc if c0==85 else c0+exp_inc
        if c1 != exp_c: bad_c+=1
        pulse_exp = 1.0 if (c0!=85 and c0+exp_inc==85) else 0.0
        if (S[i,t,32]>0) != (pulse_exp>0): bad_p+=1
        nhot = [u for u in units if S[i,t,u] > 0]; nhot=nhot[0] if nhot else None
        if nhot != ns: bad_t+=1
print(f"inc mismatches: {bad_inc}, counter: {bad_c}, pulse: {bad_p}, transition: {bad_t} of {S.shape[0]*(S.shape[1]-1)}")
