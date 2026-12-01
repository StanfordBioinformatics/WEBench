# WHY: Compute the exact 'stuff' value per hot unit: stuff = 128h1+h10+16h17+h18+32h22+h23/2+h29+64h33.
import numpy as np
z = np.load('/work/pass_1.npz')
S = z['source__state']; X = np.load('/work/probe1.npy')
units = [1,5,9,10,11,14,17,18,22,23,29,33,35,37,38,40]
# coefficients
coef = {1:128, 10:1, 17:16, 18:1, 22:32, 23:0.5, 29:1, 33:64}
cnt = S[:,:,41]/8.0
# collect inc per (hot unit at t-1)
from collections import defaultdict
tab = defaultdict(set)
for i in range(S.shape[0]):
    for t in range(1, S.shape[1]):
        hot = [u for u in units if S[i,t-1,u] > 0]; hot=hot[0] if hot else None
        c0, c1 = cnt[i,t-1], cnt[i,t]
        wrap = S[i,t-1,32] > 0
        inc = (c1-c0) if not wrap else c1
        tab[hot].add(inc)
for u in units:
    print(f"hot u{u}: incs observed {sorted(tab[u])}, predicted stuff={coef.get(u,0)}")
