# WHY: h41 = 8*min(c,85)? No: h41_t = relu(stuff + h41_{t-1} - 85*pulse_{t-1}):
# recompute - actually h41 is the counter value with relu clipping at 85.
import numpy as np
z = np.load('/work/pass_1.npz')
S = z['source__state']; X = np.load('/work/probe1.npy')
k,T,_ = S.shape
# check: does h41/8 equal min(c,85) where c is the mod-85 counter?
units = [1,5,9,10,11,14,17,18,22,23,29,33,35,37,38,40]
grp = {1:'A',10:'A',22:'A',23:'A', 5:'B',9:'B',14:'B',35:'B', 17:'C',18:'C',29:'C',33:'C', 11:'D',37:'D',38:'D',40:'D'}
cnt = S[:,:,41]/8.0
i=4
c=0.0
print("t, h41/8, c")
for t in range(20):
    hot=[u for u in units if S[i,t,u]>0]; hot=hot[0] if hot else None
    inc = 1.0 if (hot is not None and grp[hot] in ('A','C')) else 0.0
    print(t, cnt[i,t], "hot", hot, "grp", grp[hot] if hot else None)
