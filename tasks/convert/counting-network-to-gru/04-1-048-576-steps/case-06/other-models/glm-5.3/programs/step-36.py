# WHY: Extract the exact FSM transition table (16 one-hot states), the increment
# per state, and identify the state encoding (shift register of past signs?).
import numpy as np
z = np.load('/work/pass_1.npz')
S = z['source__state']; X = np.load('/work/probe1.npy')
k,T,_ = S.shape
units = [1,5,9,10,11,14,17,18,22,23,29,33,35,37,38,40]
P = S[:,:,units]
pats, inv = np.unique(P.reshape(-1,16), axis=0, return_inverse=True)
inv = inv.reshape(k,T)
hot = {}
for i,p in enumerate(pats):
    j = int(np.argmax(p)); hot[i] = units[j]
print("pattern -> hot unit:", hot)
# transition table
from collections import defaultdict
tab = defaultdict(set)
for i in range(k):
    for t in range(1,T):
        tab[(inv[i,t-1], int(X[i,t,0]), int(X[i,t,1]))].add(inv[i,t])
det = all(len(v)==1 for v in tab.values())
print("deterministic:", det, "num (state,combo) pairs seen:", len(tab))
for s in range(16):
    row = []
    for c in [(1,1),(1,-1),(-1,1),(-1,-1)]:
        v = tab.get((s,c[0],c[1]))
        row.append(hot[list(v)[0]] if v and len(v)==1 else v)
    print(f"state {hot[s]:3d}: ++->{row[0]}  +--> {row[1]}  -+->{row[2]}  -->{row[3]}")
# is the state a function of recent sign history? check: state vs last 4 signs
def hist_id(m):
    # try to identify state as function of (x0,x1) of last m steps
    import itertools
    for m in (2,3,4):
        mapping = {}
        ok = True
        for i in range(k):
            for t in range(T):
                h = tuple(X[i,t+1-qq, :2].astype(int).tolist() for qq in range(1,m+1)) if t+1>=m else None
                if h is None: continue
                key = tuple(tuple(row) for row in h)
                if key in mapping:
                    if mapping[key] != inv[i,t]: ok=False; break
                else: mapping[key] = inv[i,t]
            if not ok: break
        if ok and len(mapping) >= 14:
            return m, mapping
    return None, None
m, mapping = hist_id(4)
print("state determined by last", m, "sign pairs?", mapping is not None)
if mapping:
    for key in sorted(mapping): print(key, "->", hot[mapping[key]])
