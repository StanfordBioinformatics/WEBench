# WHY: The counter increment is stuff(h_{t-1})/8 - a function of the PREVIOUS
# state only (U[41]=0). Verify: inc_t = 1 iff s_{t-1} in {1,10,17,18,22,23,29,33,38,40}.
import numpy as np
z = np.load('/work/pass_1.npz')
S = z['source__state']; X = np.load('/work/probe1.npy')
units = [1,5,9,10,11,14,17,18,22,23,29,33,35,37,38,40]
inc0 = {5,9,11,14,35,37}
cnt = S[:,:,41]/8.0
bad=0; first=[]
for i in range(S.shape[0]):
    for t in range(1, S.shape[1]):
        c0, c1 = cnt[i,t-1], cnt[i,t]
        wrap = S[i,t-1,32] > 0
        inc = (c1 - c0) if not wrap else c1
        hot = [u for u in units if S[i,t-1,u] > 0]
        hot = hot[0] if hot else None
        exp = 0.0 if hot in inc0 else 1.0
        if inc != exp:
            bad+=1
            if len(first)<5: first.append((i,t,hot,inc,exp,wrap))
print("mismatches:", bad, "of", S.shape[0]*(S.shape[1]-1), first)
# and the counter law: c_t = c_{t-1}+inc_t unless c_{t-1}=85 -> c_t=inc_t; pulse=[c_t=85]
bad2=0
for i in range(S.shape[0]):
    for t in range(1, S.shape[1]):
        c0, c1 = cnt[i,t-1], cnt[i,t]
        hot = [u for u in units if S[i,t-1,u] > 0]; hot=hot[0] if hot else None
        inc = 0.0 if hot in inc0 else 1.0
        exp = inc if c0==85 else c0+inc
        if c1 != exp: bad2+=1
        pulse_exp = 1.0 if (c0+inc==85 and c0!=85) else 0.0
        if (S[i,t,32]>0) != (pulse_exp>0): bad2+=1
print("counter-law + pulse mismatches:", bad2)
