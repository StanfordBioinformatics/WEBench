# WHY: Correct the clock bias using source weights and a symbolic invariant,
# not behavioral data or optimization.
import numpy as np
import sympy as sp
import shutil

scale = np.array([1, 16, 1/16, 16, 1/32, 16, 16,
                  16, 32, 1/32, 1/32, 1/4, 8, 1/8], dtype=np.float64)
A = scale[:, None] * W["W"] / scale[None, :]
bb = scale * W["b"]
relations = []
for x, q in [(4, 11), (10, 7), (5, 9)]:
    period = -A[x, q]
    relations.append((period, bb[q], period + bb[q]))
    assert period + bb[q] == 3
print("Source (reset coefficient, pulse bias, sum):", relations)

# Generic invariant requires the pulse preactivation to equal 1
# at the symbolic pre-pulse counter coordinate P-2.
P, B = sp.symbols("P B", integer=True)
derived_bias = sp.solve(sp.Eq(P - 2 + B, 1), B)[0]
assert sp.simplify(derived_bias - (3-P)) == 0
print("Symbolically derived pulse bias:", derived_bias)

shutil.copyfile("/work/answer.npz", "/work/clock_bias_v1.npz")
with np.load("/work/answer.npz") as f:
    target = {name: f[name].copy() for name in f.files}
for j in range(4):
    period = int(-target["W"][2*j, 2*j+1])
    target["b"][2*j+1] = float(derived_bias.subs(P, period))
np.savez("/work/answer.npz", **target)
print("Corrected target biases:", target["b"])
