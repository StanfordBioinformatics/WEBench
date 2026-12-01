# WHY: compute exact rational forward for first point again, but with careful relu.
import numpy as np
from fractions import Fraction

A_W1 = W['A_W1']; A_b1 = W['A_b1']; A_W2 = W['A_W2']; A_b2 = W['A_b2']
A_W3 = W['A_W3']; A_b3 = W['A_b3']; A_W4 = W['A_W4']; A_b4 = W['A_b4']

B_W1 = W['B_W1']; B_b1 = W['B_b1']; B_W2 = W['B_W2']; B_b2 = W['B_b2']
B_W3 = W['B_W3']; B_b3 = W['B_b3']; B_W4 = W['B_W4']; B_b4 = W['B_b4']

def to_frac(arr):
    if arr.ndim == 1:
        return [Fraction.from_float(float(v)) for v in arr]
    else:
        return [[Fraction.from_float(float(v)) for v in row] for row in arr]

A_W1_f = to_frac(A_W1); A_b1_f = to_frac(A_b1)
A_W2_f = to_frac(A_W2); A_b2_f = to_frac(A_b2)
A_W3_f = to_frac(A_W3); A_b3_f = to_frac(A_b3)
A_W4_f = to_frac(A_W4); A_b4_f = to_frac(A_b4)

B_W1_f = to_frac(B_W1); B_b1_f = to_frac(B_b1)
B_W2_f = to_frac(B_W2); B_b2_f = to_frac(B_b2)
B_W3_f = to_frac(B_W3); B_b3_f = to_frac(B_b3)
B_W4_f = to_frac(B_W4); B_b4_f = to_frac(B_b4)

x_float = np.array([-0.25091976, 0.90142861, 0.46398788, 0.19731697, -0.68796272, -0.68801096,
              -0.88383278, 0.73235229, 0.20223002, 0.41614516, -0.95883101, 0.9398197,
              0.66488528, -0.57532178, -0.63635007, -0.63319098])
x = [Fraction.from_float(v) for v in x_float]

def forward(W1,b1,W2,b2,W3,b3,W4,b4,x):
    h1 = []
    for i in range(256):
        z = b1[i]
        row = W1[i]
        for j in range(16):
            z += row[j] * x[j]
        h1.append(z if z > 0 else Fraction(0,1))
    h2 = []
    for i in range(256):
        z = b2[i]
        row = W2[i]
        for j in range(256):
            z += row[j] * h1[j]
        h2.append(z if z > 0 else Fraction(0,1))
    h3 = []
    for i in range(256):
        z = b3[i]
        row = W3[i]
        for j in range(256):
            z += row[j] * h2[j]
        h3.append(z if z > 0 else Fraction(0,1))
    y = b4[0]
    row = W4[0]
    for j in range(256):
        y += row[j] * h3[j]
    return y

yA = forward(A_W1_f, A_b1_f, A_W2_f, A_b2_f, A_W3_f, A_b3_f, A_W4_f, A_b4_f, x)
yB = forward(B_W1_f, B_b1_f, B_W2_f, B_b2_f, B_W3_f, B_b3_f, B_W4_f, B_b4_f, x)
print("yA =", yA)
print("yB =", yB)
print("equal:", yA == yB)
print("float:", float(yA))
