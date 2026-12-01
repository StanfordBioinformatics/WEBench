# WHY: Compile the stated finite-state mechanism directly from its weights,
# and certify roundoff using whole-domain affine bounds, without evaluating inputs.
import numpy as np
from fractions import Fraction as F
import json

src = {k: np.array(W[k], dtype=np.float64, copy=True) for k in
       ("transition_zero", "transition_one", "initial", "accept", "encoding", "offset")}
T0, T1 = src["transition_zero"], src["transition_one"]
initial, accept = src["initial"], src["accept"]
E, offset = src["encoding"], src["offset"]
n, length, width = 20, 16, 56

for T in (T0, T1):
    assert T.shape == (n, n)
    assert np.all((T == 0) | (T == 1))
    assert np.all(T.sum(axis=1) == 1)
assert np.all((initial == 0) | (initial == 1)) and initial.sum() == 1
assert np.all((accept == 0) | (accept == 1))

# Desired initialization before undoing the supplied affine encoding:
# bank0 = (initial @ T0) * (1-x[0])
# bank1 = (initial @ T1) * x[0]
# register = x
A = np.zeros((length, width), dtype=np.float64)
a = np.zeros(width, dtype=np.float64)
p0, p1 = initial @ T0, initial @ T1
A[0, :n] = -p0
a[:n] = p0
A[0, n:2*n] = p1
A[:, 2*n:] = np.eye(length)

U = np.linalg.solve(E, A)
c = a - offset @ U

# Let s = bank0 + bank1 and z = register[1].
# Next bank0 = ReLU(s @ T0 - 2*z).
# Next bank1 = ReLU(s @ T1 + 2*z - 2).
RW = np.zeros((width, width), dtype=np.float64)
RW[:n, :n] = T0
RW[n:2*n, :n] = T0
RW[:n, n:2*n] = T1
RW[n:2*n, n:2*n] = T1
RW[2*n+1, :n] = -2.0
RW[2*n+1, n:2*n] = 2.0
for j in range(length-1):
    RW[2*n+j+1, 2*n+j] = 1.0
b = np.zeros(width, dtype=np.float64)
b[n:2*n] = -2.0

V = np.zeros((width, 1), dtype=np.float64)
V[:n, 0] = accept
V[n:2*n, 0] = accept
d = np.zeros(1, dtype=np.float64)

tensors = {"U": U, "c": c, "W": RW, "b": b, "V": V, "d": d}
assert all(v.dtype == np.float64 and np.isfinite(v).all() for v in tensors.values())
assert sum(v.size for v in tensors.values()) == 4201
np.savez("/work/answer.npz", **tensors)

# CERTIFICATE: all arithmetic below concerns coefficients and uniform bounds,
# not outputs or activations at any particular input.
#
# The fixed input encoding is exactly evaluable on Boolean inputs: all
# summands lie on a small dyadic grid, including every intermediate sum.
assert np.all(E * 16 == np.rint(E * 16))
assert np.all(offset * 16 == np.rint(offset * 16))
grid_mass = np.abs(E * 16).sum(axis=0) + np.abs(offset * 16)
assert np.max(grid_mass) < 2**53

EF = [[F(float(v)) for v in row] for row in E]
UF = [[F(float(v)) for v in row] for row in U]
of = [F(float(v)) for v in offset]
cf = [F(float(v)) for v in c]
zero = F(0)
q_abs = []
for j in range(length):
    lower = of[j] + sum((min(zero, EF[i][j]) for i in range(length)), zero)
    upper = of[j] + sum((max(zero, EF[i][j]) for i in range(length)), zero)
    q_abs.append(max(abs(lower), abs(upper)))

unit_roundoff = F(1, 2**53)
def gamma(k):
    return k * unit_roundoff / (1 - k * unit_roundoff)

# Exact rational residuals of the stored float64 tensors, plus conservative
# roundoff for a 16-term dot product and bias addition.
initial_error = []
affine_residual_bounds = []
for j in range(width):
    residual = []
    for i in range(length):
        residual.append(
            sum((EF[i][k] * UF[k][j] for k in range(length)), zero)
            - F(float(A[i, j]))
        )
    constant_residual = (
        sum((of[k] * UF[k][j] for k in range(length)), zero)
        + cf[j] - F(float(a[j]))
    )
    residual_bound = sum((abs(v) for v in residual), zero) + abs(constant_residual)
    magnitude = sum((q_abs[k] * abs(UF[k][j]) for k in range(length)), zero) + abs(cf[j])
    affine_residual_bounds.append(residual_bound)
    initial_error.append(residual_bound + gamma(40) * magnitude)

# The register only copies nonnegative entries, so its error does not grow.
bit_error = max(initial_error[2*n:])
state_error = sum(initial_error[:2*n], zero)
initial_state_error = state_error
minimum_margin = F(1)

# Row-stochastic transitions are nonexpansive in l1. The inactive bank has
# margin 1; the active bank adds at most 2*n*bit_error + n*roundoff per step.
for step in range(length-1):
    roundoff = gamma(128) * (5 + state_error + 2 * bit_error)
    inactive_margin = 1 - state_error - 2 * bit_error - roundoff
    assert inactive_margin > 0
    minimum_margin = min(minimum_margin, inactive_margin)
    state_error += 2 * n * bit_error + n * roundoff

output_error = state_error + gamma(128) * (1 + state_error)
assert output_error < F(1, 10**7)

certificate = {
    "method": "Exact rational coefficient residuals and whole-domain roundoff bounds; no network executions",
    "encoding_condition_number": float(np.linalg.cond(E)),
    "maximum_encoding_grid_mass": float(np.max(grid_mass)),
    "maximum_exact_affine_residual_bound": float(max(affine_residual_bounds)),
    "initial_state_l1_error_bound": float(initial_state_error),
    "register_coordinate_error_bound": float(bit_error),
    "inactive_bank_margin_lower_bound": float(minimum_margin),
    "final_output_absolute_error_bound": float(output_error),
    "parameter_count": sum(v.size for v in tensors.values()),
}
with open("/work/certificate.json", "w") as f:
    json.dump(certificate, f, indent=2)
print(json.dumps(certificate, indent=2))
print("Saved /work/answer.npz")
