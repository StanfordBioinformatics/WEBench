# WHY: Verify exact contribution of A0 at the corner where z3_0 is max.
import numpy as np
from fractions import Fraction

A_W1 = W['A_W1']; A_b1 = W['A_b1']; A_W2 = W['A_W2']; A_b2 = W['A_b2']; A_W3 = W['A_W3']; A_b3 = W['A_b3']; A_W4 = W['A_W4']; A_b4 = W['A_b4']
B_W1 = W['B_W1']; B_b1 = W['B_b1']; B_W2 = W['B_W2']; B_b2 = W['B_b2']; B_W3 = W['B_W3']; B_b3 = W['B_b3']; B_W4 = W['B_W4']; B_b4 = W['B_b4']

x = np.array([-1., 1., 1., 1., 1., 1., 1., -1., -1., -1., -1., -1., 1., 1., -1., -1.])
x_frac = [Fraction(x[j]) for j in range(16)]

def forward_network(W1, b1, W2, b2, W3, b3, W4, b4, x_frac, trace=False):
    z1 = [Fraction(b1[i]) for i in range(256)]
    for i in range(256):
        for j in range(16):
            z1[i] += Fraction(W1[i, j]) * x_frac[j]
    h1 = [max(Fraction(0), z) for z in z1]
    z2 = [Fraction(b2[i]) for i in range(256)]
    for i in range(256):
        for j in range(256):
            z2[i] += Fraction(W2[i, j]) * h1[j]
    h2 = [max(Fraction(0), z) for z in z2]
    z3 = [Fraction(b3[i]) for i in range(256)]
    for i in range(256):
        for j in range(256):
            z3[i] += Fraction(W3[i, j]) * h2[j]
    h3 = [max(Fraction(0), z) for z in z3]
    y = Fraction(b4[0])
    for j in range(256):
        y += Fraction(W4[0, j]) * h3[j]
    if trace:
        return y, z1, h1, z2, h2, z3, h3
    return y

yA, z1A, h1A, z2A, h2A, z3A, h3A = forward_network(A_W1, A_b1, A_W2, A_b2, A_W3, A_b3, A_W4, A_b4, x_frac, trace=True)
print("A0 z3:", float(z3A[0]))
print("A0 h3:", float(h3A[0]))
print("A0 contribution:", float(Fraction(A_W4[0,0]) * h3A[0]))
print("yA:", float(yA))

yB, z1B, h1B, z2B, h2B, z3B, h3B = forward_network(B_W1, B_b1, B_W2, B_b2, B_W3, B_b3, B_W4, B_b4, x_frac, trace=True)
print("yB:", float(yB))
print("diff:", float(yA - yB))

# Check if there is any B unit with same pre-activation as A0?
print("Any B unit with z3 equal to A0?")
for j in range(256):
    if z3B[j] == z3A[0]:
        print(f"  B{j}: z3={float(z3B[j])}, h3={float(h3B[j])}, W4={float(B_W4[0,j])}")
