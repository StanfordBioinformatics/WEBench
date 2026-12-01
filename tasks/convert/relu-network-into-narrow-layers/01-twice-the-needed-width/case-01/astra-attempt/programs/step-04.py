# WHY: Generate test inputs without evaluating either network. LPs find witnesses
# on source preactivation hyperplanes; weight identities identify affine second-layer rows.
import numpy as np
from scipy.optimize import linprog

S = np.load("/work/source_weights.npz")
W1, b1 = S["src_W1"], S["src_b1"]
W2, b2 = S["src_W2"], S["src_b2"]
lo, hi = S["box_lo"], S["box_hi"]

rng = np.random.default_rng(4062026)
random_inputs = rng.uniform(lo, hi, size=(8, 3))
np.save("/work/random_inputs.npy", random_inputs)

# Merge proportional first-layer affine forms in the absolute-value expansion.
T = np.column_stack([W1, b1])
refs, groups = [], []
for i in range(11):
    for j, ref in enumerate(refs):
        nz = np.flatnonzero(T[ref])
        ratio = T[i, nz[0]] / T[ref, nz[0]]
        if np.array_equal(T[i], ratio * T[ref]):
            groups[j].append((i, ratio))
            break
    else:
        refs.append(i)
        groups.append([(i, 1.0)])
absolute_coefficients = np.column_stack([
    0.5 * sum((abs(ratio) * W2[:, i] for i, ratio in group), np.zeros(14))
    for group in groups
])
affine_matrix = 0.5 * (W2 @ W1)
affine_bias = 0.5 * (W2 @ b1) + b2
assert np.all(absolute_coefficients[[0, 6]] == 0)

equations = [(W1[i], b1[i], f"first-layer row {i}") for i in [0, 1, 2, 5, 9, 10]]
equations += [(affine_matrix[i], affine_bias[i], f"second-layer row {i}") for i in [0, 6]]

# Maximize normalized distance from box faces subject to each hyperplane.
width = hi-lo
Aub = np.vstack([
    np.column_stack([-np.eye(3), width]),
    np.column_stack([ np.eye(3), width])
])
bub = np.r_[-lo, hi]
witnesses = []
for normal, offset, name in equations:
    result = linprog(
        [0., 0., 0., -1.], A_ub=Aub, b_ub=bub,
        A_eq=np.r_[normal, 0.][None, :], b_eq=[-offset],
        bounds=[(float(lo[i]), float(hi[i])) for i in range(3)] + [(0., 0.5)],
        method="highs")
    assert result.success, result.message
    witnesses.append(result.x[:3])
    print(name, "LP witness", result.x[:3], "box margin", result.x[3])
np.save("/work/kink_inputs.npy", np.array(witnesses, dtype=np.float64))
print("Saved random_inputs.npy and kink_inputs.npy; no networks evaluated.")
