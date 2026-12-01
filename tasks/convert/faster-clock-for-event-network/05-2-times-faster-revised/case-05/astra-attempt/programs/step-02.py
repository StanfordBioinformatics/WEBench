# WHY: Apply an invertible positive diagonal coordinate change to the weights,
# exposing the source's algebraic mechanism. This does not evaluate a network.
import numpy as np
from fractions import Fraction

a = np.load("/work/source_arrays.npz")
s = np.array([
    1/2, 1/8, 1/2, 4, 32, 1/4, 1, 32, 1/16,
    1, 32, 1/8, 16, 1/16, 1, 8, 32
], dtype=np.float64)
names = [
    "pC", "xD", "xA", "qA_unused", "pA", "pD", "unused",
    "qB", "pF", "qE", "e", "dC", "xC", "pB", "pE", "xB", "xE"
]
M = s[:, None] * a["W"] / s[None, :]
d = s * a["b"]
R = a["V"] / s[None, :]
initial = s * a["h0"]

def f(v):
    return str(Fraction(float(v)))

for i, name in enumerate(names):
    terms = [f"{f(M[i,j])}*{names[j]}" for j in np.flatnonzero(M[i])]
    if d[i] != 0:
        terms.append(f(d[i]))
    print(f"{name}' = relu(" + " + ".join(terms) + ")")
print("Transformed initial-state tensor:", dict(zip(names, initial)))
print("Transformed readout:")
print(R)
print("Readout bias:", a["c"])
np.savez("/work/normalized_source.npz", W=M, b=d, V=R, c=a["c"], h0=initial)
