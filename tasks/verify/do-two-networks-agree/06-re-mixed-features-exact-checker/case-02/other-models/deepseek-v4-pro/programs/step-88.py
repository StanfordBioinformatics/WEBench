# WHY: Evaluate A3[1] pre-activation on random points to see sign.
import numpy as np
from fractions import Fraction

def to_frac(arr):
    if arr.ndim == 1:
        return [Fraction.from_float(float(v)) for v in arr]
    else:
        return [[Fraction.from_float(float(v)) for v in row] for row in arr]

A_W1 = to_frac(W['A_W1']); A_b1 = to_frac(W['A_b1'])
A_W2 = to_frac(W['A_W2']); A_b2 = to_frac(W['A_b2'])
A_W3 = to_frac(W['A_W3']); A_b3 = to_frac(W['A_b3'])

def relu(z):
    return z if z > 0 else Fraction(0,1)

def pre_A3(i, x):
    h1 = [relu(A_b1[k] + sum(A_W1[k][j]*x[j] for j in range(16))) for k in range(256)]
    h2 = [relu(A_b2[k] + sum(A_W2[k][j]*h1[j] for j in range(256))) for k in range(256)]
    z = A_b3[i] + sum(A_W3[i][j]*h2[j] for j in range(256))
    return z

np.random.seed(0)
min_val = float('inf')
max_val = float('-inf')
for _ in range(1000):
    xf = np.random.uniform(-1, 1, 16)
    x = [Fraction.from_float(v) for v in xf]
    z = pre_A3(1, x)
    val = float(z)
    if val < min_val: min_val = val
    if val > max_val: max_val = val
    if _ < 5:
        print(f"z = {val}")
print(f"min: {min_val}, max: {max_val}")
