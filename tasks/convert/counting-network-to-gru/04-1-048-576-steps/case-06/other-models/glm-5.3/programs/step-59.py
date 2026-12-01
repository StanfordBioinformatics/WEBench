# WHY: inc depends on both the previous state and the combo. Extract the exact
# 64-entry table and verify it, plus the counter/pulse laws.
import numpy as np
z = np.load('/work/pass_1.npz')
S = z['source__state']; X = np.load('/work/probe1.npy')
units = [1,5,9,10,11,14,17,18,22,23,29,33,35,37,38,40]
cnt = S[:,:,41]/8.0
tab = {}
conflict = 0
for i in range(S.shape[0]):
    for t in range(1, S.shape[1]):
        hot = [u for u in units if S[i,t-1,u] > 0]; hot=hot[0] if hot else None
        combo = (int(X[i,t,0]), int(X[i,t,1]))
        c0, c1 = cnt[i,t-1], cnt[i,t]
        wrap = S[i,t-1,32]>0
        inc = (c1-c0) if not wrap else c1
        key = (hot, combo)
        if key in tab:
            if tab[key]!=inc: conflict+=1
        else: tab[key]=inc
print("table entries:", len(tab), "conflicts:", conflict)
inc0 = {5,9,11,14,35,37,38,40}
for key in sorted(tab, key=lambda k:(k[0],k[1])):
    print(key, "->", tab[key])
