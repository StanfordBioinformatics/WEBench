# WHY: For key read-out units (u2, u13, u0, u27, u26, u5, u36, u42, u1, u32, u30), decompose the
# pre-activation W[i]@h(t-1)+b into per-source contributions using the dump, to derive exact
# formulas (weight algebra verified against EXECUTE data).
import numpy as np
d = np.load('/work/pass_1.npz'); X = np.load('/work/p2.npy')
H = d['source__state']; Y = d['source__outputs']
z = np.load('/work/_public.npz'); W, U, b, V, c = z['W'], z['U'], z['b'], z['V'], z['c']
names = ['c11','c1m','cm1','cmm','alts','altt','ip','ap','rndA','rndB','spkP5','spkM5','altA','rnx2','reg2t','negrun']
i = names.index('rnx2')
for t in [6, 7, 8, 9, 10]:
    hp = H[i, t-2]
    for u in [2, 13, 0, 26, 5, 36, 42, 32, 30, 1]:
        pre = W[u] @ hp + b[u] + U[u] @ X[i, t-1]
        contrib = {int(j): W[u, j]*hp[j] for j in np.nonzero(W[u])[0]}
        tot = sum(contrib.values()) + b[u] + U[u] @ X[i, t-1]
        assert abs(tot - pre) < 1e-9
        nz = {k: round(v, 7) for k, v in contrib.items() if abs(v) > 1e-12}
        print(f"t={t} u{u}: pre={pre:.6g} h={H[i,t-1,u]:.6g} | contribs={nz} b={b[u]} in={U[u]@X[i,t-1]:.6g}")
    print("   x2:", X[i,t-1,2], " P,N:", max(-X[i,t-1,2],0), max(X[i,t-1,2],0))
    print()
