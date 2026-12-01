# WHY: Evaluate exact outputs at several random points to confirm equivalence.
import numpy as np
from fractions import Fraction
import random

def to_frac(arr):
    if arr.ndim == 1:
        return [Fraction.from_float(float(v)) for v in arr]
    else:
        return [[Fraction.from_float(float(v)) for v in row] for row in arr]

A_W1 = to_frac(W['A_W1']); A_b1 = to_frac(W['A_b1'])
A_W2 = to_frac(W['A_W2']); A_b2 = to_frac(W['A_b2'])
A_W3 = to_frac(W['A_W3']); A_b3 = to_frac(W['A_b3'])
A_W4 = to_frac(W['A_W4']); A_b4 = to_frac(W['A_b4'])

B_W1 = to_frac(W['B_W1']); B_b1 = to_frac(W['B_b1'])
B_W2 = to_frac(W['B_W2']); B_b2 = to_frac(W['B_b2'])
B_W3 = to_frac(W['B_W3']); B_b3 = to_frac(W['B_b3'])
B_W4 = to_frac(W['B_W4']); B_b4 = to_frac(W['B_b4'])

def relu(z):
    return z if z > 0 else Fraction(0,1)

def forward(W1,b1,W2,b2,W3,b3,W4,b4,x):
    h1 = []
    for i in range(256):
        z = b1[i]
        row = W1[i]
        for j in range(16):
            z += row[j] * x[j]
        h1.append(relu(z))
    h2 = []
    for i in range(256):
        z = b2[i]
        row = W2[i]
        for j in range(256):
            z += row[j] * h1[j]
        h2.append(relu(z))
    h3 = []
    for i in range(256):
        z = b3[i]
        row = W3[i]
        for j in range(256):
            z += row[j] * h2[j]
        h3.append(relu(z))
    y = b4[0]
    row = W4[0]
    for j in range(256):
        y += row[j] * h3[j]
    return y

# Test a few random points with exact Fractions
np.random.seed(1234)
for _ in range(5):
    x_float = np.random.uniform(-1, 1, 16)
    x = [Fraction.from_float(v) for v in x_float]
    yA = forward(A_W1,A_b1,A_W2,A_b2,A_W3,A_b3,A_W4,A_b4,x)
    yB = forward(B_W1,B_b1,B_W2,B_b2,B_W3,B_b3,B_W4,B_b4,x)
    diff = yA - yB
    print(f"yA={float(yA):.10f}, yB={float(yB):.10f}, diff={float(diff)}")
    if diff != 0:
        print("  DIFFERENCE!")
        break
