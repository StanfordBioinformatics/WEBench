# WHY: Bound float64 errors over the whole box and generate independent test
# inputs. LPs return witnesses on first-layer zero hyperplanes; no network runs.
import numpy as np
from scipy.optimize import linprog
from itertools import product

s = np.load("/work/source_weights.npz")
a = np.load("/work/answer.npz")
d = np.load("/work/design_bounds.npz")
lo, hi = s["box_lo"], s["box_hi"]
W1, b1, W2, b2, Vs, cs = [s[k] for k in
    ["src_W1", "src_b1", "src_W2", "src_b2", "src_V", "src_c"]]
u = np.finfo(np.float64).eps / 2

def bounds(A, b, l, h):
    pos, neg = np.maximum(A, 0), np.minimum(A, 0)
    return pos @ l + neg @ h + b, pos @ h + neg @ l + b

def affine_error(A, b, input_magnitude, input_error):
    operations = 2 * A.shape[1] + 2
    gamma = operations * u / (1 - operations * u)
    return (np.abs(A) @ input_error
            + gamma * (np.abs(A) @ (input_magnitude + input_error) + np.abs(b)))

X = np.maximum(np.abs(lo), np.abs(hi))
s1l, s1h = bounds(W1, b1, lo, hi)
h1l, h1h = np.maximum(s1l, 0), np.maximum(s1h, 0)
s2l, s2h = bounds(W2, b2, h1l, h1h)
h2l, h2h = np.maximum(s2l, 0), np.maximum(s2h, 0)
E1 = affine_error(W1, b1, X, np.zeros(5))
E2 = affine_error(W2, b2, h1h, E1)
Es = affine_error(Vs, cs, h2h, E2)

Et1 = affine_error(a["A1"], a["b1"], X, np.zeros(5))
g1l, g1h = d["g1_lo"], d["g1_hi"]
z2l, z2h = bounds(a["A2"], a["b2"], g1l, g1h)
g2h = np.maximum(np.abs(z2l), np.abs(z2h))
Et2 = affine_error(a["A2"], a["b2"], g1h, Et1)
Et_readout = affine_error(d["D"], d["e"], g2h, Et2)

M = np.maximum(np.abs(d["y_lo"]), np.abs(d["y_hi"]))
eps = float(d["eps"])
M_round = M + Et_readout
nonlinear_error = eps * M_round**2 + eps**2 * M_round**3 / 6
# Binary rescaling and multiplication by 1 are exact. This generous allowance
# covers standard float64 sine and softsign arithmetic on the tiny arguments.
post_roundoff = 32 * u * M_round
total_error = Es + Et_readout + nonlinear_error + post_roundoff
print("Source arithmetic error bounds:", Es)
print("Converted affine-readout error bounds:", Et_readout)
print("Total absolute-error estimates including roundoff:", total_error)
assert np.max(total_error) < 1e-5
np.savez("/work/roundoff_bounds.npz", source=Es, readout=Et_readout,
         nonlinearity=nonlinear_error, post=post_roundoff, total=total_error)

corners = np.array(list(product(*zip(lo, hi))), dtype=np.float64)
selected = corners[[0, 31, 5, 26, 10, 21, 15, 16]]
np.save("/work/test_corners.npy", selected)
rng = np.random.default_rng(60417)
np.save("/work/test_random.npy", rng.uniform(lo, hi, size=(8, 5)))

witnesses = []
for unit in [0, 2, 3, 5]:
    result = linprog(np.zeros(5), A_eq=W1[unit:unit+1],
                     b_eq=-b1[unit:unit+1], bounds=list(zip(lo, hi)),
                     method="highs")
    assert result.success
    witnesses.append(result.x)
witnesses = np.asarray(witnesses)
# Move slightly into the box; no source activations are computed.
nearby = witnesses + 1e-10 * ((lo + hi) / 2 - witnesses)
np.save("/work/test_hyperplanes.npy", np.vstack([witnesses, nearby]))
print("Prepared 8 corners, 8 random points, and 8 hyperplane/nearby points.")
