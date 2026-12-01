# WHY: Examine B's active layer 3 units at the corner point to understand how it matches A's output without A0.
import numpy as np
from fractions import Fraction

A_W1 = W['A_W1']; A_b1 = W['A_b1']; A_W2 = W['A_W2']; A_b2 = W['A_b2']; A_W3 = W['A_W3']; A_b3 = W['A_b3']; A_W4 = W['A_W4']; A_b4 = W['A_b4']
B_W1 = W['B_W1']; B_b1 = W['B_b1']; B_W2 = W['B_W2']; B_b2 = W['B_b2']; B_W3 = W['B_W3']; B_b3 = W['B_b3']; B_W4 = W['B_W4']; B_b4 = W['B_b4']

x = np.array([-1., 1., 1., 1., 1., 1., 1., -1., -1., -1., -1., -1., 1., 1., -1., -1.])
x_frac = [Fraction(x[j]) for j in range(16)]

def forward_exact(W1, b1, W2, b2, W3, b3, W4, b4, x_frac):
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
    contributions = []
    for j in range(256):
        w = Fraction(W4[0, j])
        if w != 0:
            y += w * h3[j]
            if h3[j] > 0:
                contributions.append((j, w, h3[j], w * h3[j]))
    return y, contributions

yA, contribA = forward_exact(A_W1, A_b1, A_W2, A_b2, A_W3, A_b3, A_W4, A_b4, x_frac)
yB, contribB = forward_exact(B_W1, B_b1, B_W2, B_b2, B_W3, B_b3, B_W4, B_b4, x_frac)

print("A contributions (top 10):")
for c in sorted(contribA, key=lambda x: -float(x[3]))[:10]:
    print(f"  unit {c[0]}: W4={float(c[1])}, h3={float(c[2])}, contrib={float(c[3])}")
print("B contributions (top 10):")
for c in sorted(contribB, key=lambda x: -float(x[3]))[:10]:
    print(f"  unit {c[0]}: W4={float(c[1])}, h3={float(c[2])}, contrib={float(c[3])}")

# Compare total
print(f"yA total: {float(yA)}")
print(f"yB total: {float(yB)}")
