# WHY: Compile the stated two-block finite-state mechanism and certify its
# all-input float64 error using exact affine residuals and roundoff bounds.
# This block does not evaluate a network on any input.
import numpy as np
from fractions import Fraction as F
import json

T0 = np.asarray(W["transition_zero"], dtype=np.float64)
T1 = np.asarray(W["transition_one"], dtype=np.float64)
initial = np.asarray(W["initial"], dtype=np.float64)
accept = np.asarray(W["accept"], dtype=np.float64)
E = np.asarray(W["encoding"], dtype=np.float64)
offset = np.asarray(W["offset"], dtype=np.float64)

n, L = len(initial), len(offset)
H = 2*n + L
assert (n, L, H) == (20, 16, 56)

# Desired initialization preactivation, expressed in original input coordinates:
# A = initial * ReLU(1 - 2*x[0])
# B = initial * ReLU(2*x[0] - 1)
# queue = x.
G = np.zeros((L, H), dtype=np.float64)
a = np.zeros(H, dtype=np.float64)
G[0, :n] = -2*initial
G[0, n:2*n] = 2*initial
G[:, 2*n:] = np.eye(L, dtype=np.float64)
a[:n] = initial
a[n:2*n] = -initial
U = np.linalg.solve(E, G)
c = a - offset @ U

# Tied recurrence, in row-vector convention.
R = np.zeros((H, H), dtype=np.float64)
R[:n, :n] = T0
R[n:2*n, :n] = T1
R[:n, n:2*n] = T0
R[n:2*n, n:2*n] = T1
R[2*n+1, :n] = -2
R[2*n+1, n:2*n] = 2
b = np.zeros(H, dtype=np.float64)
b[n:2*n] = -2
for j in range(1, L):
    R[2*n+j, 2*n+j-1] = 1

# The readout applies the final pending transition before reading accept.
V = np.zeros((H, 1), dtype=np.float64)
V[:n, 0] = T0 @ accept
V[n:2*n, 0] = T1 @ accept
d = np.zeros(1, dtype=np.float64)
assert np.all((V == 0) | (V == 1))

# Exact rational representations of the supplied/stored float64 coefficients.
def f(x):
    return F.from_float(float(x))

EF = [[f(z) for z in row] for row in E]
UF = [[f(z) for z in row] for row in U]
GF = [[f(z) for z in row] for row in G]
oF = [f(z) for z in offset]
cF = [f(z) for z in c]
aF = [f(z) for z in a]

# q is computed exactly: all terms are multiples of 1/16 and every partial
# sum is far below the exact-integer limit for binary64.
assert np.all(E*16 == np.round(E*16))
assert np.all(offset*16 == np.round(offset*16))
qbound = [
    abs(oF[k]) + sum(abs(EF[i][k]) for i in range(L))
    for k in range(L)
]
assert 16*max(qbound) < 2**53

u = F(1, 2**53)
def gamma(k):
    return k*u/(1-k*u)

# Affine residual bounds:
# |x @ (E@U-G) + (offset@U+c-a)| <= sum_i |residual_ij| + |bias_j|
# for every x in [0,1]^16. Add a standard dot-plus-bias rounding bound.
affine_residuals = []
init_errors = []
for j in range(H):
    coeff_residual = sum(
        abs(sum(EF[i][k]*UF[k][j] for k in range(L)) - GF[i][j])
        for i in range(L)
    )
    bias_residual = abs(
        sum(oF[k]*UF[k][j] for k in range(L)) + cF[j] - aF[j]
    )
    residual = coeff_residual + bias_residual
    magnitude = sum(qbound[k]*abs(UF[k][j]) for k in range(L)) + abs(cF[j])
    affine_residuals.append(residual)
    init_errors.append(residual + gamma(L+1)*magnitude)

start = int(np.flatnonzero(initial)[0])
other_state_columns = [j for j in range(2*n) if j not in (start, n+start)]
assert np.all(U[:, other_state_columns] == 0)
assert np.all(c[other_state_columns] == 0)

# Only one initial state unit can be positive; the other candidate has
# preactivation -1 and stays inactive.
state_init_error = max(init_errors[:2*n])
queue_error = max(init_errors[2*n:])
assert state_init_error < F(1, 4)
assert queue_error < F(1, 8)

# The queue shift is exact (one coefficient equal to 1 per output).
# Under state l1 error e, state mass <= 1+e. Every state preactivation
# has absolute-term sum <= 5+e+2*queue_error < 6.
per_unit_roundoff = 6*gamma(H+1)
state_error_bound = state_init_error + (L-1)*(
    2*n*queue_error + n*per_unit_roundoff
)
assert state_error_bound < F(1, 4)
assert 5 + state_error_bound + 2*queue_error < 6
assert state_error_bound + 2*queue_error + per_unit_roundoff < 1

# Row-stochastic transitions are l1-nonexpansive. The inactive block remains
# exactly zero by the preceding margin inequality. The active block gains
# at most 2*n*queue_error+n*per_unit_roundoff in l1 error per step.
# Final V entries are binary, so the readout adds at most 2*gamma(H+1).
output_error_bound = state_error_bound + 2*gamma(H+1)
assert output_error_bound < F(1, 10**7)

tensors = dict(U=U, c=c, W=R, b=b, V=V, d=d)
expected_shapes = dict(U=(16,56), c=(56,), W=(56,56),
                       b=(56,), V=(56,1), d=(1,))
for name, value in tensors.items():
    assert value.shape == expected_shapes[name]
    assert value.dtype == np.float64
    assert np.isfinite(value).all()
assert sum(t.size for t in tensors.values()) == 4201
np.savez("/work/answer.npz", **tensors)

report = {
    "maximum_exact_affine_residual_bound": float(max(affine_residuals)),
    "initial_state_l1_error_bound": float(state_init_error),
    "queue_coordinate_error_bound": float(queue_error),
    "recurrent_per_unit_roundoff_bound": float(per_unit_roundoff),
    "final_state_l1_error_bound": float(state_error_bound),
    "all_input_output_error_bound": float(output_error_bound),
    "bound_method": "Exact rational affine residuals plus binary64 gamma bounds",
    "network_forward_evaluations": 0,
}
with open("/work/construction_bounds.json", "w") as fp:
    json.dump(report, fp, indent=2)
print(json.dumps(report, indent=2))
print("Saved /work/answer.npz")
