# WHY: For nonzero W[i,j], k_j-k_i must make W[i,j]*2^(k_j-k_i) a small dyadic.
# Collect valid shift intervals and solve for consistent k (one global dof).
import numpy as np
from fractions import Fraction as F
d = np.load('/work/_public.npz')
W,U,b,V,c = d['W'],d['U'],d['b'],d['V'],d['c']
n = 42
vals = set()
for denom in (1,2,4,8,16,32,64,128,256):
    for num in range(-64,65): vals.add(F(num,denom))
NICE = np.array(sorted(vals))
def shift_range(x):
    # all integer s with x*2^s nice
    lo, hi = None, None
    for s in range(-40,41):
        v = x * 2.0**s
        if v != 0 and np.abs(NICE - v).min() < 1e-9:
            if lo is None: lo = s
            hi = s
    return lo, hi

# constraints: k_j - k_i in [lo,hi] for W[i,j] != 0
cons = []
for i in range(n):
    for j in range(n):
        if W[i,j] != 0:
            lo, hi = shift_range(W[i,j])
            cons.append((i,j,lo,hi))
# Bellman-Ford style: k_j <= k_i + hi, k_j >= k_i + lo  ->  shortest paths
INF = 10**9
# maximize k with upper bounds: k_j - k_i <= hi
# solve via difference constraints; use iteration
k = np.zeros(n)
for it in range(200):
    changed = False
    for (i,j,lo,hi) in cons:
        if k[j] - k[i] > hi + 1e-9:
            k[j] = k[i] + hi; changed = True
        if k[j] - k[i] < lo - 1e-9:
            k[j] = k[i] + lo; changed = True
    if not changed: break
print("k (with global dof 0):", k.astype(int))
# check all constraints satisfied
bad = [(i,j,lo,hi) for (i,j,lo,hi) in cons if not (lo-1e-9 <= k[j]-k[i] <= hi+1e-9)]
print("violations:", len(bad))
np.save('/work/k.npy', k)
Wd = np.zeros_like(W)
for i in range(n):
    for j in range(n):
        if W[i,j] != 0: Wd[i,j] = W[i,j] * 2**(k[j]-k[i])
print("descaled W entries range:", np.abs(Wd[Wd!=0]).min(), np.abs(Wd[Wd!=0]).max())
for i in range(n):
    ins = [(j, Wd[i,j]) for j in range(n) if Wd[i,j] != 0]
    print(f"ROW {i:2d}: " + " ".join(f"h{j}*{v:g}" for j,v in ins) +
          f" | U={U[i,0]*2**-k[i]:g},{U[i,1]*2**-k[i]:g},{U[i,2]*2**-k[i]:g} | b={b[i]*2**-k[i]:g}")
