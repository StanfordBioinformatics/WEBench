# WHY: Compile the stated bank-and-shift-register construction and bound its
# error uniformly over the Boolean domain, using weights only—not network runs.
import numpy as np
from fractions import Fraction as F
import json

P = np.load("/work/program_arrays.npz")
T0, T1 = P["transition_zero"], P["transition_one"]
s0, accept = P["initial"], P["accept"]
encoding, offset = P["encoding"], P["offset"]
n, L = s0.size, encoding.shape[0]
H = 2*n + L
assert (n, L, H) == (20, 16, 56)

# Desired affine initializer before undoing the supplied encoding:
# banks = ((1-x[0])*s0, x[0]*s0), register = x.
A = np.zeros((L, H), dtype=np.float64)
a = np.zeros(H, dtype=np.float64)
A[0, :n] = -s0
A[0, n:2*n] = s0
A[:, 2*n:] = np.eye(L)
a[:n] = s0

U = np.linalg.solve(encoding, A)
c = a - offset @ U

# Both next banks receive the decoded state, with opposite bit gates.
R = np.zeros((H, H), dtype=np.float64)
b = np.zeros(H, dtype=np.float64)
R[:n, :n] = T0
R[:n, n:2*n] = T0
R[n:2*n, :n] = T1
R[n:2*n, n:2*n] = T1
R[2*n+1, :n] = -2.0
R[2*n+1, n:2*n] = 2.0
b[n:2*n] = -2.0

# Left shift: register initially holds x[0],...,x[15].
for j in range(L-1):
    R[2*n+j+1, 2*n+j] = 1.0

# Decode the transition selected by the final symbol before accepting.
V = np.zeros((H, 1), dtype=np.float64)
V[:n, 0] = T0 @ accept
V[n:2*n, 0] = T1 @ accept
d = np.zeros(1, dtype=np.float64)
assert np.all((V == 0) | (V == 1))

np.savez("/work/answer.npz", U=U, c=c, W=R, b=b, V=V, d=d)

# Exact rational residuals for the stored float64 coefficients.
# The following bounds cover all Boolean inputs simultaneously.
def rational_matrix(M):
    return [[F(float(v)) for v in row] for row in M]

Ef = rational_matrix(encoding)
Uf = rational_matrix(U)
Af = rational_matrix(A)
of = [F(float(v)) for v in offset]
cf = [F(float(v)) for v in c]
af = [F(float(v)) for v in a]
eps = F(1, 2**53)

def gamma(k):
    return k*eps / (1-k*eps)

g17, g57 = gamma(17), gamma(57)
q_abs = [sum(abs(Ef[i][j]) for i in range(L)) + abs(of[j])
         for j in range(L)]
q_round = [g17*z for z in q_abs]

init_errors = []
residual_bounds = []
for j in range(H):
    linear_residual = sum(
        abs(sum(Ef[i][k]*Uf[k][j] for k in range(L)) - Af[i][j])
        for i in range(L)
    )
    bias_residual = abs(
        sum(of[k]*Uf[k][j] for k in range(L)) + cf[j] - af[j]
    )
    residual = linear_residual + bias_residual
    residual_bounds.append(residual)
    propagated_q_error = sum(q_round[k]*abs(Uf[k][j]) for k in range(L))
    dot_magnitude = (
        sum((q_abs[k]+q_round[k])*abs(Uf[k][j]) for k in range(L))
        + abs(cf[j])
    )
    init_errors.append(residual + propagated_q_error + g17*dot_magnitude)

state_error = sum(init_errors[:2*n])  # L1 error across both banks.
initial_state_error = state_error
register_error = max(init_errors[2*n:])  # Uniform coordinate error.
minimum_inactive_margin = F(1)

# Register shifts are exact copies. Row-stochastic transitions do not
# increase L1 error. An inactive bank stays strictly below zero.
for step in range(L-1):
    arithmetic_error = g57*(5 + state_error + 2*register_error)
    inactive_margin = 1 - state_error - 2*register_error - arithmetic_error
    assert inactive_margin > 0
    minimum_inactive_margin = min(minimum_inactive_margin, inactive_margin)
    state_error += 2*n*register_error + n*arithmetic_error

output_error = state_error + g57*(1 + state_error)
assert output_error < F(1, 10_000_000)

report = {
    "max_uniform_affine_residual": float(max(residual_bounds)),
    "initial_state_L1_error_bound": float(initial_state_error),
    "register_coordinate_error_bound": float(register_error),
    "minimum_inactive_bank_margin": float(minimum_inactive_margin),
    "final_state_L1_error_bound": float(state_error),
    "uniform_output_error_bound": float(output_error),
    "network_evaluations": 0
}
with open("/work/construction_bounds.json", "w") as f:
    json.dump(report, f, indent=2)
print(json.dumps(report, indent=2))
print("Saved /work/answer.npz")
