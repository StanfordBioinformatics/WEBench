# WHY: Apply a positive diagonal change of coordinates to the weights, not to a trajectory.
import numpy as np
import sympy as sp

names = ["pE", "xD", "xC", "zC", "pC", "pF", "xE", "gAB", "eE",
         "zA", "pD", "xF", "pB", "xA", "gCD", "pA", "eD", "xB", "zB"]
scales = [sp.Rational(1,32), sp.Rational(1,32), 2, 16, 32,
          sp.Rational(1,2), 2, 16, 16, 16, 4, sp.Rational(1,4),
          sp.Rational(1,2), sp.Rational(1,4), 32, 4,
          sp.Rational(1,16), sp.Rational(1,4), 8]
rat = lambda a: sp.Matrix(np.asarray(a)).applyfunc(lambda v: sp.Rational(float(v)))
D = sp.diag(*scales)
A = D.inv() * rat(W["W"]) * D
b = D.inv() * rat(W["b"])
R = rat(W["V"]) * D
initial = D.inv() * rat(W["h0"])
symbols = sp.Matrix(sp.symbols(" ".join(names)))
for i, name in enumerate(names):
    print(f"{name}' = relu({sp.expand((A * symbols + b)[i])})")
print("Normalized supplied initial coordinates:",
      {names[i]: initial[i] for i in range(19) if initial[i] != 0})
for j in range(4):
    print(f"y{j} =", sp.expand((R * symbols + rat(W["c"]))[j]))
for n in [522, 1432, 1340, 716, 1070, 423]:
    print("modulus", n, "factorization", sp.factorint(n))
