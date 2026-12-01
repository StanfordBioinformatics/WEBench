# WHY: Empirically test proportionality of pre-activations of A2[2] and B2[3] over many random points.
import numpy as np
from fractions import Fraction

def to_frac(arr):
    if arr.ndim == 1:
        return [Fraction.from_float(float(v)) for v in arr]
    else:
        return [[Fraction.from_float(float(v)) for v in row] for row in arr]

A_W1 = to_frac(W['A_W1']); A_b1 = to_frac(W['A_b1'])
A_W2 = to_frac(W['A_W2']); A_b2 = to_frac(W['A_b2'])
B_W1 = to_frac(W['B_W1']); B_b1 = to_frac(W['B_b1'])
B_W2 = to_frac(W['B_W2']); B_b2 = to_frac(W['B_b2'])

def relu(z):
    return z if z > 0 else Fraction(0,1)

def pre_activation_A2(i, x):
    h1 = [relu(A_b1[k] + sum(A_W1[k][j]*x[j] for j in range(16))) for k in range(256)]
    z = A_b2[i] + sum(A_W2[i][k]*h1[k] for k in range(256))
    return z

def pre_activation_B2(i, x):
    h1 = [relu(B_b1[k] + sum(B_W1[k][j]*x[j] for j in range(16))) for k in range(256)]
    z = B_b2[i] + sum(B_W2[i][k]*h1[k] for k in range(256))
    return z

np.random.seed(123456)
x_vals = np.random.uniform(-1, 1, (20, 16))
ratios = []
for xf in x_vals:
    x = [Fraction.from_float(v) for v in xf]
    zA = pre_activation_A2(2, x)
    zB = pre_activation_B2(3, x)
    if zA != 0:
        r = zB / zA
        ratios.append(float(r))
print("Ratios:", ratios)
if len(set(ratios)) == 1:
    print("Constant ratio!")
else:
    print("Varying ratio, min:", min(ratios), "max:", max(ratios))
