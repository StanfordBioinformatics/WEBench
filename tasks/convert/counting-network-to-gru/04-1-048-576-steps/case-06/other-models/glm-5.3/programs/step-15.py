# WHY: h' = D P h_old gives W' = D P W_old P^T D^{-1}, U' = D P U_old, b' = D P b_old,
# V' = V_old P^T D^{-1} with D = diag(2^k). So with per-unit k_i:
#   U[i]*2^-k_i, b[i]*2^-k_i, V[:,i]*2^k_i, W[i,j]*2^(k_j-k_i)
# must all be small hand-built dyadics. Recover k_i per unit.
import numpy as np
from fractions import Fraction as F
d = np.load('/work/_public.npz')
W,U,b,V,c = d['W'],d['U'],d['b'],d['V'],d['c']
n = 42
NICE = set()
for denom in (1,2,4,8,16,32,64,128):
    for num in range(-32,33):
        NICE.add(Fraction(num,denom))
NICE = np.array(sorted(NICE))
def is_nice(x):
    if x == 0: return True
    return np.abs(NICE - x).min() < 1e-12

cand = {}
for i in range(n):
    ok = []
    for k in range(-30,31):
        s = 2.0**(-k)
        u_ok = all(is_nice(v) for v in U[i]*s)
        b_ok = is_nice(b[i]*s)
        v_ok = all(is_nice(v) for v in V[:,i]*(1.0/s))
        if u_ok and b_ok and v_ok: ok.append(k)
    cand[i] = ok
    print(f"unit {i:2d}: candidate k = {ok}")
