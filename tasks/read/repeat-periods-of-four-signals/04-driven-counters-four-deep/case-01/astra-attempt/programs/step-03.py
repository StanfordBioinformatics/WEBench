# WHY: Transform the coefficients into integer-valued clock/counter coordinates.
# This is an algebraic change of basis only, with no recurrent updates.
import numpy as np
from math import lcm
import sympy as sp

names = [
    "A1", "E1", "A", "B1", "E3", "G0", "B3", "X3",
    "B4", "X4", "E4", "U4", "X2", "X1", "B2long",
    "B5", "B", "a", "beta", "U2", "B2short", "E2", "U1"
]
s = np.array([
    1/4, 1/8, 4, 1/8, 32, 1/32, 1/8, 2,
    2, 1/2, 1/32, 1/8, 32, 1, 4,
    1/8, 1, 1/16, 1/8, 1/16, 1/16, 1/8, 1/4
], dtype=np.float64)

M = W["W"] * s[None, :] / s[:, None]
d = W["b"] / s
R = W["V"] * s[None, :]
z0 = W["h0"] / s

assert np.all(M == np.rint(M))
assert np.all(d == np.rint(d))
assert np.all(z0 == np.rint(z0))

for i, name in enumerate(names):
    terms = [f"{int(M[i,k]):+d}*{names[k]}" for k in np.flatnonzero(M[i])]
    if d[i]:
        terms.append(f"{int(d[i]):+d}")
    print(f"{name}' = relu({' '.join(terms)}); supplied initial coordinate {int(z0[i])}")
for j in range(4):
    terms = [f"{R[j,k]:+g}*{names[k]}" for k in np.flatnonzero(R[j])]
    print(f"y{j} = {' '.join(terms)} {W['c'][j]:+g}")

P = lcm(152, 428)
print("Clock moduli and factorizations:", [(n, sp.factorint(n)) for n in (152,428)])
print("Coincidence spacing if compatible:", P)
print("Counter moduli:", 488, 234, 66, 220)
print("Cascaded spacings:",
      P*488, P*488*234, P*488*234*66, P*488*234*66*220)
