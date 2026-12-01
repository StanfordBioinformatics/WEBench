# WHY: Inspect weight scales and compute interval bounds for the affine term;
# this uses weights and domain bounds only, without running either network.
import numpy as np

S = np.asarray(W["src_W"], dtype=np.float64)
b = np.asarray(W["src_b"], dtype=np.float64)
A = np.asarray(W["src_A"], dtype=np.float64)
c = np.asarray(W["src_c"], dtype=np.float64)
lo = np.asarray(W["box_lo"], dtype=np.float64)
hi = np.asarray(W["box_hi"], dtype=np.float64)

B = (0.5 * A) @ S
a = (0.5 * A) @ b
term_lo = np.minimum(B * lo[None, :], B * hi[None, :])
term_hi = np.maximum(B * lo[None, :], B * hi[None, :])
lower = a + np.sum(term_lo, axis=1)
upper = a + np.sum(term_hi, axis=1)

for name, x in [("src_W", S), ("src_b", b), ("src_A", A),
                ("src_c", c), ("box_lo", lo), ("box_hi", hi), ("B", B)]:
    print(name, "shape", x.shape, "max_abs", float(np.max(np.abs(x))))
print("Affine lower bounds:", lower)
print("Affine upper bounds:", upper)
