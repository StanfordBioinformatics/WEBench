# WHY: Group unstable layer-1 units of A and B by exact positive proportionality of (w,b) using rational arithmetic; count distinct groups and overlap between the networks.
import numpy as np
from fractions import Fraction
Wt = np.load('/work/weights.npz')
def classify1(W1, b1):
    s = np.abs(W1).sum(1)
    lo, up = b1 - s, b1 + s
    kind = np.where(up <= 0, 0, np.where(lo >= 0, 1, 2))
    return kind
keys = {}
info = {}
for N in 'AB':
    W1 = Wt[N+'_W1']; b1 = Wt[N+'_b1']
    kind = classify1(W1, b1)
    info[N] = kind
    for i in range(256):
        if kind[i] != 2: continue
        v = [Fraction(float(t)) for t in list(W1[i]) + [b1[i]]]
        nz = [abs(t) for t in v if t != 0]
        sc = nz[0]
        key = tuple(t / sc for t in v)
        keys.setdefault(key, []).append((N, i, sc))
print("distinct groups:", len(keys))
onlyA = [k for k, v in keys.items() if all(t[0]=='A' for t in v)]
onlyB = [k for k, v in keys.items() if all(t[0]=='B' for t in v)]
both = [k for k, v in keys.items() if any(t[0]=='A' for t in v) and any(t[0]=='B' for t in v)]
print("onlyA", len(onlyA), "onlyB", len(onlyB), "both", len(both))
from collections import Counter
print("group sizes A:", Counter(sum(1 for t in v if t[0]=='A') for v in keys.values()))
print("group sizes B:", Counter(sum(1 for t in v if t[0]=='B') for v in keys.values()))
# show the A-only and B-only groups in float
for k in onlyA[:10]:
    print("A-only", keys[k][0][:2], [float(t) for t in k])
for k in onlyB[:10]:
    print("B-only", keys[k][0][:2], [float(t) for t in k])
