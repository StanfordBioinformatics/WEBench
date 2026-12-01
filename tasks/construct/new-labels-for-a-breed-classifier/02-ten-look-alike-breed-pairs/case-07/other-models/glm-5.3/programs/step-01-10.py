# WHY: Check (a) whether o[2] matches the componentwise-max candidate, (b) duplicate /
# near-duplicate rows in fc2_w, (c) whether some fc2_w rows are linear combinations
# (e.g. sums) of other rows — this may explain why pair sums of W rows match sums of
# *different* source units.
import numpy as np, itertools

def get(name):
    try:
        v = W[name] if isinstance(W, dict) else None
        if v is not None: return np.asarray(v, dtype=np.float64)
    except Exception: pass
    try: return np.asarray(getattr(W, name), dtype=np.float64)
    except Exception: pass
    return np.asarray(globals()[name], dtype=np.float64)

fc2_w = get('fc2_w'); fc2_b = get('fc2_b')

out = np.load('/work/execute_1_outputs.npy', allow_pickle=True)
src = np.stack([np.asarray(o[0][0]).ravel() for o in out])
c1 = np.stack([np.asarray(o[1][0]).ravel() for o in out])
c2 = np.stack([np.asarray(o[2][0]).ravel() for o in out])
pairs = [(0,3),(6,8),(2,5),(11,17),(13,16),(15,19),(12,14),(7,18),(9,10),(1,4)]

sums = np.stack([src[:,a]+src[:,b] for a,b in pairs], axis=1)
maxs = np.stack([np.maximum(src[:,a],src[:,b]) for a,b in pairs], axis=1)
print("o[1] vs sums  max|diff| per class:", np.round(np.max(np.abs(c1-sums),axis=0),4))
print("o[1] vs maxes max|diff| per class:", np.round(np.max(np.abs(c1-maxs),axis=0),4))
print("o[2] vs sums  max|diff| per class:", np.round(np.max(np.abs(c2-sums),axis=0),4))
print("o[2] vs maxes max|diff| per class:", np.round(np.max(np.abs(c2-maxs),axis=0),4))

print("\nfc2_w rank:", np.linalg.matrix_rank(fc2_w))
C = fc2_w @ fc2_w.T
n = np.linalg.norm(fc2_w, axis=1)
cos = C / np.outer(n, n)
iu, ju = np.triu_indices(20, 1)
order = np.argsort(-cos[iu, ju])
print("top-10 row cosine pairs:")
for k in order[:10]:
    print(f"  rows {iu[k]},{ju[k]}: cos={cos[iu[k],ju[k]]:.4f}")
print("min row cosine pair:", iu[order[-1]], ju[order[-1]], cos[iu[order[-1]], ju[order[-1]]])
