# WHY: Inspect weights and compute box bounds for the exact algebraic conversion;
# no network is evaluated on any input.
import numpy as np

S = np.asarray(W["src_W"], dtype=np.float64)
b = np.asarray(W["src_b"], dtype=np.float64)
A = np.asarray(W["src_A"], dtype=np.float64)
c = np.asarray(W["src_c"], dtype=np.float64)
lo = np.asarray(W["box_lo"], dtype=np.float64)
hi = np.asarray(W["box_hi"], dtype=np.float64)

L = (0.5 * A) @ S
lower = np.maximum(L, 0) @ lo + np.minimum(L, 0) @ hi
upper = np.maximum(L, 0) @ hi + np.minimum(L, 0) @ lo

print("Source shapes:", S.shape, b.shape, A.shape, c.shape)
print("Maximum absolute source coefficient:",
      max(np.max(np.abs(x)) for x in (S, b, A, c)))
print("Box endpoint range:", float(lo.min()), float(hi.max()))
print("Linear-term box lower bounds:", lower)
print("Linear-term box upper bounds:", upper)
print("Maximum absolute linear coefficient:", float(np.max(np.abs(L))))
