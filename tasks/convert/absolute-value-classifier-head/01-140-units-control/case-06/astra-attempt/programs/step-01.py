# WHY: Inspect weight magnitudes and bound the linear residual over the box, without running a network.
import numpy as np

for name in ("src_W", "src_b", "src_A", "src_c", "box_lo", "box_hi"):
    x = np.asarray(W[name])
    print(name, "shape", x.shape, "finite", np.isfinite(x).all(),
          "min", x.min(), "max", x.max())

S = np.asarray(W["src_W"], dtype=np.float64)
b = np.asarray(W["src_b"], dtype=np.float64)
A = np.asarray(W["src_A"], dtype=np.float64)
c = np.asarray(W["src_c"], dtype=np.float64)
lo = np.asarray(W["box_lo"], dtype=np.float64)
hi = np.asarray(W["box_hi"], dtype=np.float64)
L = 0.5 * (A @ S)
g = c + 0.5 * (A @ b)
lower = np.maximum(L, 0) @ lo + np.minimum(L, 0) @ hi
upper = np.maximum(L, 0) @ hi + np.minimum(L, 0) @ lo
print("Linear residual max coefficient:", np.max(np.abs(L)))
print("Linear residual intercept:", g)
print("Box lower bounds:", lower)
print("Box upper bounds:", upper)
