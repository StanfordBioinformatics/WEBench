# WHY: Evaluate both networks exactly on the first unique point to check if difference is non-zero.
import numpy as np
from fractions import Fraction

A_W1 = W['A_W1']; A_b1 = W['A_b1']; A_W2 = W['A_W2']; A_b2 = W['A_b2']; A_W3 = W['A_W3']; A_b3 = W['A_b3']; A_W4 = W['A_W4']; A_b4 = W['A_b4']
B_W1 = W['B_W1']; B_b1 = W['B_b1']; B_W2 = W['B_W2']; B_b2 = W['B_b2']; B_W3 = W['B_W3']; B_b3 = W['B_b3']; B_W4 = W['B_W4']; B_b4 = W['B_b4']

# Load the first point
points = np.load('/work/unique_points.npy')
x0 = points[0]  # shape (16,)
print("x0:", x0)

def relu(z):
    return max(Fraction(0), z)

def forward_exact(W1, b1, W2, b2, W3, b3, W4, b4, x):
    # x: list of Fractions
    z1 = [Fraction(b1[i]) for i in range(256)]
    for i in range(256):
        for j in range(16):
            z1[i] += Fraction(W1[i, j]) * x[j]
    h1 = [relu(z) for z in z1]
    z2 = [Fraction(b2[i]) for i in range(256)]
    for i in range(256):
        for j in range(256):
            z2[i] += Fraction(W2[i, j]) * h1[j]
    h2 = [relu(z) for z in z2]
    z3 = [Fraction(b3[i]) for i in range(256)]
    for i in range(256):
        for j in range(256):
            z3[i] += Fraction(W3[i, j]) * h2[j]
    h3 = [relu(z) for z in z3]
    y = Fraction(b4[0])
    for j in range(256):
        y += Fraction(W4[0, j]) * h3[j]
    return y

x_frac = [Fraction(x0[j]) for j in range(16)]
yA = forward_exact(A_W1, A_b1, A_W2, A_b2, A_W3, A_b3, A_W4, A_b4, x_frac)
yB = forward_exact(B_W1, B_b1, B_W2, B_b2, B_W3, B_b3, B_W4, B_b4, x_frac)
print("yA:", yA, " = ", float(yA))
print("yB:", yB, " = ", float(yB))
print("Difference:", yA - yB, " = ", float(yA - yB))
