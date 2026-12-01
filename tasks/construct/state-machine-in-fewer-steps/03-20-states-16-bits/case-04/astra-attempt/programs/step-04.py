# WHY: Construct weights from the stated gated-state mechanism, then certify
# a uniform floating-point error bound using coefficient algebra only.
# No network is evaluated on any input.
import numpy as np
from fractions import Fraction as F
from pathlib import Path

T0 = np.asarray(W["transition_zero"], dtype=np.float64)
T1 = np.asarray(W["transition_one"], dtype=np.float64)
initial = np.asarray(W["initial"], dtype=np.float64)
accept = np.asarray(W["accept"], dtype=np.float64)
E = np.asarray(W["encoding"], dtype=np.float64)
offset = np.asarray(W["offset"], dtype=np.float64)

S, L = initial.size, E.shape[0]
H = 2*S + L
assert (S, L, H) == (20, 16, 56)

# Desired affine initialization before ReLU:
# A = initial*(1-x[0]), B = initial*x[0], register = x.
D = np.zeros((L, H), dtype=np.float64)
D[0, :S] = -initial
D[0, S:2*S] = initial
D[:, 2*S:] = np.eye(L, dtype=np.float64)
a = np.zeros(H, dtype=np.float64)
a[:S] = initial

U = np.linalg.solve(E, D)
c = a - offset @ U

R = np.zeros((H, H), dtype=np.float64)
b = np.zeros(H, dtype=np.float64)

# Both destination blocks first receive z = A*T0 + B*T1.
R[:S, :S] = T0
R[S:2*S, :S] = T1
R[:S, S:2*S] = T0
R[S:2*S, S:2*S] = T1

# Gate using register[1], the next unprocessed input bit.
# The factor two gives the inactive block a margin of at least one.
R[2*S + 1, :S] = -2.0
R[2*S + 1, S:2*S] = 2.0
b[S:2*S] = -2.0

# Shift register left, introducing zero at its right end.
for j in range(L - 1):
    R[2*S + j + 1, 2*S + j] = 1.0

# Apply the final delayed transition in the linear readout.
V = np.zeros((H, 1), dtype=np.float64)
V[:S, 0] = T0 @ accept
V[S:2*S, 0] = T1 @ accept
d = np.zeros(1, dtype=np.float64)
assert np.all((V == 0) | (V == 1))

tensors = dict(U=U, c=c, W=R, b=b, V=V, d=d)
assert all(v.dtype == np.float64 and np.isfinite(v).all()
           for v in tensors.values())
np.savez("/work/answer.npz", **tensors)

# Exact rational arithmetic on the stored float64 coefficients.
def fv(v):
    return [F.from_float(float(x)) for x in v]

Ef = [fv(row) for row in E]
Uf = [fv(row) for row in U]
Df = [fv(row) for row in D]
of, cf, af = fv(offset), fv(c), fv(a)

unit_roundoff = F(1, 2**53)
def gamma(k):
    return k * unit_roundoff / (1 - k * unit_roundoff)

# For every Boolean x, |x E + offset| <= Q componentwise.
Q = [sum(abs(Ef[i][k]) for i in range(L)) + abs(of[k])
     for k in range(L)]
qerr = [gamma(L + 1) * q for q in Q]

initial_error = []
coefficient_residuals = []
bias_residuals = []
for j in range(H):
    residual = sum(
        abs(sum(Ef[i][k] * Uf[k][j] for k in range(L)) - Df[i][j])
        for i in range(L)
    )
    bias_residual = abs(
        sum(of[k] * Uf[k][j] for k in range(L)) + cf[j] - af[j]
    )
    propagated_q_error = sum(qerr[k] * abs(Uf[k][j]) for k in range(L))
    initialization_roundoff = gamma(L + 1) * (
        sum((Q[k] + qerr[k]) * abs(Uf[k][j]) for k in range(L))
        + abs(cf[j])
    )
    coefficient_residuals.append(residual)
    bias_residuals.append(bias_residual)
    initial_error.append(
        residual + bias_residual + propagated_q_error
        + initialization_roundoff
    )

# ReLU is 1-Lipschitz. Register shifts copy nonnegative floats exactly.
rho = max(initial_error[2*S:])
state_error = sum(initial_error[:2*S])
initial_state_error = state_error
minimum_inactive_margin = F(1)

# Each transition preserves the l1 norm of nonnegative row states.
# Inactive blocks stay zero by their margin; only one state block can
# accumulate the per-coordinate gate and arithmetic errors.
for step in range(L - 1):
    rounding = gamma(H + 1) * (5 + state_error + 2*rho)
    inactive_margin = 1 - (state_error + 2*rho + rounding)
    assert inactive_margin > 0
    minimum_inactive_margin = min(minimum_inactive_margin, inactive_margin)
    state_error += 2*S*rho + S*rounding

output_error_bound = state_error + gamma(H + 1) * (1 + state_error)
assert output_error_bound < F(1, 10**7)

def upper_decimal(value):
    return np.nextafter(float(value), np.inf)

report = [
    "Construction/certificate block: no network evaluations.",
    f"Parameter count: {sum(v.size for v in tensors.values())}",
    f"Encoding condition number: {np.linalg.cond(E):.12g}",
    f"Max affine coefficient residual bound: "
    f"{upper_decimal(max(coefficient_residuals)):.17g}",
    f"Max affine bias residual bound: "
    f"{upper_decimal(max(bias_residuals)):.17g}",
    f"Initial state l1 error bound: "
    f"{upper_decimal(initial_state_error):.17g}",
    f"Register coordinate error bound: {upper_decimal(rho):.17g}",
    f"Inactive-block margin lower bound: "
    f"{np.nextafter(float(minimum_inactive_margin), -np.inf):.17g}",
    f"Uniform final absolute-error bound: "
    f"{upper_decimal(output_error_bound):.17g}",
    "Bound uses standard float64 dot-product roundoff inequalities.",
]
Path("/work/certificate.txt").write_text("\n".join(report) + "\n")
print("\n".join(report))
print("Wrote /work/answer.npz")
