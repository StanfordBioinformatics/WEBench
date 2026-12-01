# WHY: Apply an exact positive diagonal change of coordinates to the weights;
# this reveals the recurrence algebra without evaluating any trajectory.
import sympy as sp
import numpy as np
from pathlib import Path

names = ["zC", "gDE", "gBC", "pF", "pD", "xA", "xE", "xF",
         "xB", "zB", "gAB", "pA", "xC", "zD", "xD", "pB",
         "pE", "pC", "zA"]
s = list(map(sp.Rational, ["2", "8", "4", "8", "16", "32", "1/16",
                          "16", "1/4", "2", "2", "1", "1/32",
                          "1", "2", "2", "1/32", "4", "1/16"]))
D = sp.diag(*s)
A = D * sp.Matrix(W["W"].tolist()) * D.inv()
bb = D * sp.Matrix(W["b"].tolist())
A = A.applyfunc(sp.Rational)
bb = bb.applyfunc(sp.Rational)
symbols = sp.Matrix(sp.symbols(" ".join(names)))
for i, name in enumerate(names):
    print(f"{name}' = relu({sp.expand((A*symbols + bb)[i])})")

initial = (D * sp.Matrix(W["h0"].tolist())).applyfunc(sp.Rational)
print("Normalized supplied initial constants:", dict(zip(names, initial)))
out = (sp.Matrix(W["V"].tolist()) * D.inv()).applyfunc(sp.Rational)
cc = sp.Matrix(W["c"].tolist()).applyfunc(sp.Rational)
for j in range(4):
    print(f"y{j} = {sp.expand((out*symbols+cc)[j])}")

Path("/work").mkdir(exist_ok=True)
np.savez("/work/normalized_algebra.npz",
         A=np.array(A.tolist(), dtype=np.float64),
         b=np.array(bb, dtype=np.float64).reshape(-1),
         h0=np.array(initial, dtype=np.float64).reshape(-1),
         V=np.array(out.tolist(), dtype=np.float64),
         c=np.array(cc, dtype=np.float64).reshape(-1))
