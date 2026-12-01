# WHY: Correct the pulse bias by solving the stated invariant's symbolic identity,
# independently of measured outputs; no behavioral fitting or network evaluation.
import numpy as np
import sympy as sp

u, v, L, bv = sp.symbols("u v L bv")
counter_preactivation = u + 1 - L*v
pulse_preactivation = u - L*v + bv
solution = sp.solve(
    counter_preactivation - (L-2) - pulse_preactivation, bv
)[0]
assert sp.simplify(solution - (3-L)) == 0
print("Invariant-implied pulse bias:", solution)

old = np.load("/work/answer.npz")
a = {k: old[k].copy() for k in old.files}
np.savez("/work/initial_clock_design.npz", **a)
for j, period in enumerate([143, 9152, 9152]):
    a["b"][2*j+1] = int(solution.subs(L, period))
np.savez("/work/answer.npz", **a)
print("Corrected b:", a["b"])
print("Unchanged h0:", a["h0"])
