# WHY: Load the source arrays and inspect their structure for exact-reduction opportunities:
# output-unreachable (droppable) units, exactly duplicate units (identical gate/candidate rows,
# which always hold equal values and can be merged), state-independent units, A-vs-B relations, ranks.
import numpy as np
from collections import defaultdict

def get(name):
    try:
        return np.array(W[name], dtype=np.float64)
    except Exception:
        return np.array(globals().get(name), dtype=np.float64)

names = ["A_W_ih","A_W_hh","A_b_ih","A_b_hh","A_V","A_c","B_W_ih","B_W_hh","B_b_ih","B_b_hh","B_V","B_c"]
D = {n: get(n) for n in names}
np.savez("/work/srcs.npz", **D)
for n in names:
    print(n, D[n].shape, "max|.|=%.6g" % float(np.abs(D[n]).max()))
print("A_W_ih vs B_W_ih maxdiff:", float(np.abs(D['A_W_ih']-D['B_W_ih']).max()))
print("A_V vs B_V maxdiff:", float(np.abs(D['A_V']-D['B_V']).max()))

for src in ["A","B"]:
    Wih=D[f"{src}_W_ih"]; Whh=D[f"{src}_W_hh"]; bih=D[f"{src}_b_ih"]; bhh=D[f"{src}_b_hh"]; V=D[f"{src}_V"]; c=D[f"{src}_c"]
    H = Whh.shape[1]
    print(f"========== {src} ==========")
    print("c:", c)
    sig = []
    for i in range(H):
        sig.append(np.concatenate([Wih[[i,H+i,2*H+i],:].ravel(),
                                   Whh[[i,H+i,2*H+i],:].ravel(),
                                   bih[[i,H+i,2*H+i]], bhh[[i,H+i,2*H+i]]]).astype(np.float64))
    S = np.array(sig)
    groups = defaultdict(list)
    for i in range(H):
        groups[S[i].tobytes()].append(i)
    dupgroups = [v for v in groups.values() if len(v) > 1]
    print("exact duplicate groups (identical own rows):", dupgroups)
    nn = []
    for i in range(H):
        d = np.linalg.norm(S - S[i], axis=1); d[i] = np.inf
        j = int(np.argmin(d)); nn.append((i, j, float(d[j])))
    print("sorted nearest-neighbor signature distances:", np.round(sorted([x[2] for x in nn]), 8))
    print("pairs with dist<1e-6:", [(i,j,round(d,10)) for (i,j,d) in nn if d < 1e-6])
    rel = set(int(i) for i in range(H) if np.any(V[:, i] != 0))
    frontier = list(rel)
    while frontier:
        v = frontier.pop()
        for u in range(H):
            if u not in rel and np.any(Whh[[v, H+v, 2*H+v], u] != 0):
                rel.add(u); frontier.append(u)
    print("relevant:", len(rel), "irrelevant units:", sorted(set(range(H))-rel))
    stindep = [i for i in range(H) if np.all(Whh[[i,H+i,2*H+i],:]==0)]
    print("units with all-zero W_hh rows:", stindep)
    zc = [i for i in range(H) if np.all(Whh[:,i]==0)]
    zv = [i for i in range(H) if np.all(V[:,i]==0)]
    print("zero W_hh cols:", zc, " zero V cols:", zv)
    print("rank Whh:", np.linalg.matrix_rank(Whh), "rank V:", np.linalg.matrix_rank(V),
          "rank [Whh;V]:", np.linalg.matrix_rank(np.vstack([Whh,V])))
    print("num distinct exact signatures:", len(groups))
