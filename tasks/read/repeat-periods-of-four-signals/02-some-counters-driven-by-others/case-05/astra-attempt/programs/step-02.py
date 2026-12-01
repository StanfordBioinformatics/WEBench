# WHY: Re-express the weights and supplied initial state in normalized coordinates.
# This is a positive diagonal change of basis, not a recurrence evaluation.
import numpy as np
import sympy as sp

names = ["xA", "xB", "pA", "e", "xE", "zA", "o2", "pD",
         "xF", "pB", "zC", "pF", "xC", "pC", "zB", "xD",
         "o1", "zD", "pE"]
s = np.array([1/8, 32, 16, 8, 4, 1/4, 1/8, 1/4,
              1/2, 32, 1/2, 1/4, 32, 1, 1, 4, 1/16, 1/32, 16])
A = s[:, None] * W["W"] / s[None, :]
d = s * W["b"]
R = W["V"] / s[None, :]
q_initial = s * W["h0"]
assert np.all(A == np.round(A))
assert np.all(d == np.round(d))
assert np.all(q_initial == np.round(q_initial))
symbols = sp.symbols(" ".join(names))
for i, name in enumerate(names):
    expr = sum(int(A[i,j]) * symbols[j] for j in range(19)) + int(d[i])
    print(f"{name}' = relu({expr}); supplied initial coordinate = {int(q_initial[i])}")
for j in range(4):
    expr = sum(sp.Rational(float(R[j,i])) * symbols[i] for i in range(19))
    print(f"y{j} = {expr + sp.Rational(float(W['c'][j]))}")
np.savez("/work/normalized_analysis.npz", A=A, d=d, R=R, q_initial=q_initial)
