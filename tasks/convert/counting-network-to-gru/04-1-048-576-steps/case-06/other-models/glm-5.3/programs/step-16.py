# WHY: With h' = D P h_old: U[i]*2^-k_i, b[i]*2^-k_i, V[:,i]*2^k_i, W[i,j]*2^(k_j-k_i)
# must all be small hand-built dyadics. Recover k_i per unit.
import numpy as np
from fractions import Fraction as F
d = np.load('/work/_public.npz')
W,U,b,V,c = d['W'],d['U'],d['b'],d['V'],d['c']
n = 42
vals = set()
for denom in (1,2,4,8,16,32,64,128,256):
    for num in range(-64,65):
        vals.add(F(num,denom))
NICE = np.array(sorted(vals))
def is_nice(x, tol=1e-12):
    if x == 0: return True
    return np.abs(NICE - x).min() < tol

for i in range(n):
    ok = []
    for k in range(-30,31):
        s = 2.0**(-k)
        if all(is_nice(v) for v in U[i]*s) and is_nice(b[i]*s) \
           and all(is_nice(v) for v in V[:,i]*(1.0/s)):
            ok.append(k)
    print(f"unit {i:2d}: k = {ok}")
