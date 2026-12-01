# WHY: compute exact rational outputs using Fraction to verify |diff| > 1
import numpy as np
from fractions import Fraction

x_float = np.array([-0.25091976, 0.90142861, 0.46398788, 0.19731697, -0.68796272, -0.68801096,
              -0.88383278, 0.73235229, 0.20223002, 0.41614516, -0.95883101, 0.9398197,
              0.66488528, -0.57532178, -0.63635007, -0.63319098], dtype=np.float64)
x = [Fraction.from_float(v) for v in x_float]

def tensor_to_frac(arr):
    if arr.ndim == 1:
        return [Fraction.from_float(v) for v in arr]
    else:
        return [[Fraction.from_float(v) for v in row] for row in arr]

A_W1 = tensor_to_frac(W['A_W1'])
A_b1 = tensor_to_frac(W['A_b1'])
A_W2 = tensor_to_frac(W['A_W2'])
A_b2 = tensor_to_frac(W['A_b2'])
A_W3 = tensor_to_frac(W['A_W3'])
A_b3 = tensor_to_frac(W['A_b3'])
A_W4 = tensor_to_frac(W['A_W4'])
A_b4 = tensor_to_frac(W['A_b4'])

B_W1 = tensor_to_frac(W['B_W1'])
B_b1 = tensor_to_frac(W['B_b1'])
B_W2 = tensor_to_frac(W['B_W2'])
B_b2 = tensor_to_frac(W['B_b2'])
B_W3 = tensor_to_frac(W['B_W3'])
B_b3 = tensor_to_frac(W['B_b3'])
B_W4 = tensor_to_frac(W['B_W4'])
B_b4 = tensor_to_frac(W['B_b4'])

def relu(z):
    return z if z > 0 else Fraction(0,1)

def forward(W1, b1, W2, b2, W3, b3, W4, b4, x):
    # layer 1
    h1 = []
    for i in range(256):
        z = b1[i]
        row = W1[i]
        for j in range(16):
            z += row[j] * x[j]
        h1.append(relu(z))
    # layer 2
    h2 = []
    for i in range(256):
        z = b2[i]
        row = W2[i]
        for j in range(256):
            z += row[j] * h1[j]
        h2.append(relu(z))
    # layer 3
    h3 = []
    for i in range(256):
        z = b3[i]
        row = W3[i]
        for j in range(256):
            z += row[j] * h2[j]
        h3.append(relu(z))
    # output
    y = b4[0]
    row = W4[0]
    for j in range(256):
        y += row[j] * h3[j]
    return y

yA = forward(A_W1, A_b1, A_W2, A_b2, A_W3, A_b3, A_W4, A_b4, x)
yB = forward(B_W1, B_b1, B_W2, B_b2, B_W3, B_b3, B_W4, B_b4, x)

print("yA =", yA)
print("yB =", yB)
print("yA - yB =", yA - yB)
print("abs diff =", abs(yA - yB))
print("diff > 1:", abs(yA - yB) > 1)
print("float of diff:", float(yA - yB))
