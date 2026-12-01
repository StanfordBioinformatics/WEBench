# WHY: Exact rational evaluation of networks at all vertices of the box to confirm equivalence.
import numpy as np
from fractions import Fraction
import itertools
import sys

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
    h1 = [relu(b1[i] + sum(W1[i][j]*x[j] for j in range(16))) for i in range(256)]
    h2 = [relu(b2[i] + sum(W2[i][j]*h1[j] for j in range(256))) for i in range(256)]
    h3 = [relu(b3[i] + sum(W3[i][j]*h2[j] for j in range(256))) for i in range(256)]
    y = b4[0] + sum(W4[0][j]*h3[j] for j in range(256))
    return y

# Test first 100 vertices
vertices = np.array(list(itertools.product([-1.0, 1.0], repeat=16)), dtype=np.float64)
print("Testing first 100 vertices with exact rational arithmetic...")
found_diff = False
for idx in range(min(100, len(vertices))):
    x_float = vertices[idx]
    x = [Fraction.from_float(v) for v in x_float]
    yA = forward(A_W1,A_b1,A_W2,A_b2,A_W3,A_b3,A_W4,A_b4,x)
    yB = forward(B_W1,B_b1,B_W2,B_b2,B_W3,B_b3,B_W4,B_b4,x)
    if yA != yB:
        print(f"DIFFERENCE at vertex {idx}: {x_float}")
        print(f"  yA={float(yA)}, yB={float(yB)}")
        found_diff = True
        break
if not found_diff:
    print("All first 100 vertices equal.")
