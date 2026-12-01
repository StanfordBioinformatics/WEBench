# WHY: Apply an exact diagonal change of coordinates to the weights, exposing
# symbolic counter and gate equations; this does not run the network.
import numpy as np
from fractions import Fraction

names = [
    "a_count", "x8", "e_count", "p10", "q12", "unused",
    "x10", "q10", "x12", "p7", "p12", "B", "A",
    "x7", "q8", "e_pulse", "p8", "q7", "C", "a_pulse", "F"
]
s = np.array([
    16, 1/8, 16, 2, 2, 1/4, 16, 1, 4, 1/4, 1/32,
    1/16, 8, 1/4, 1/32, 1/2, 1/4, 1/32, 8, 1/4, 1/32
], dtype=np.float64)
A = s[:, None] * W["W"] / s[None, :]
d = s * W["b"]
R = W["V"] / s[None, :]
z0 = s * W["h0"]

def fmt(v):
    return str(Fraction(float(v)))

for i, name in enumerate(names):
    terms = [f"({fmt(A[i,j])})*{names[j]}" for j in range(21) if A[i,j] != 0]
    if d[i] != 0:
        terms.append(fmt(d[i]))
    print(f"{name}' = relu(" + " + ".join(terms) + f"); initial={fmt(z0[i])}")
for i in range(4):
    terms = [f"({fmt(R[i,j])})*{names[j]}" for j in range(21) if R[i,j] != 0]
    print(f"y{i} = " + " + ".join(terms) + f" + ({fmt(W['c'][i])})")

np.savez("/work/normalized_source.npz", W=A, b=d, V=R, c=W["c"], h0=z0)
np.save("/work/source_start.npy", W["h0"][None, :])
