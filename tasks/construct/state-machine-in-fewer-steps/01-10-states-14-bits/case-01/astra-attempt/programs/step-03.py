# WHY: Construct weights algebraically and bound numerical error over the entire Boolean domain.
# This block propagates error bounds only; it does not evaluate any network on an input.
import numpy as np
from fractions import Fraction as F
import json
import os

T0 = np.asarray(W["transition_zero"], dtype=np.float64)
T1 = np.asarray(W["transition_one"], dtype=np.float64)
initial = np.asarray(W["initial"], dtype=np.float64)
accept = np.asarray(W["accept"], dtype=np.float64)
E = np.asarray(W["encoding"], dtype=np.float64)
offset = np.asarray(W["offset"], dtype=np.float64)
S, L = T0.shape[0], E.shape[0]
H = 2*S + L
assert (S, L, H) == (10, 14, 34)
for T in (T0, T1):
    assert np.all((T == 0) | (T == 1))
    assert np.all(T.sum(axis=1) == 1)
assert np.all((initial == 0) | (initial == 1)) and initial.sum() == 1
assert np.all((accept == 0) | (accept == 1))

# Desired initialization before ReLU:
# A = (1-x[0]) * (initial @ T0), B = x[0] * (initial @ T1), r = x.
p0, p1 = initial @ T0, initial @ T1
M = np.zeros((L, H), dtype=np.float64)
a = np.zeros(H, dtype=np.float64)
M[0, :S] = -p0
M[0, S:2*S] = p1
M[:, 2*S:] = np.eye(L)
a[:S] = p0
U = np.linalg.solve(E, M)
c = a - offset @ U

# Row-vector recurrence. r[1] supplies the next symbol; r shifts left.
RW = np.zeros((H, H), dtype=np.float64)
b = np.zeros(H, dtype=np.float64)
RW[:S, :S] = T0
RW[S:2*S, :S] = T0
RW[:S, S:2*S] = T1
RW[S:2*S, S:2*S] = T1
RW[2*S+1, :S] = -2.0
RW[2*S+1, S:2*S] = 2.0
b[S:2*S] = -2.0
for j in range(L-1):
    RW[2*S+j+1, 2*S+j] = 1.0

V = np.zeros((H, 1), dtype=np.float64)
V[:S, 0] = accept
V[S:2*S, 0] = accept
d = np.zeros(1, dtype=np.float64)

os.makedirs("/work", exist_ok=True)
np.savez("/work/answer.npz", U=U, c=c, W=RW, b=b, V=V, d=d)

# Exact-rational analysis of the stored float64 initialization coefficients.
def frac(v):
    return F.from_float(float(v))
Ef = [[frac(v) for v in row] for row in E]
Uf = [[frac(v) for v in row] for row in U]
of = [frac(v) for v in offset]
cf = [frac(v) for v in c]
Mf = [[frac(v) for v in row] for row in M]
af = [frac(v) for v in a]

residual = []
for j in range(H):
    r = abs(sum(of[k]*Uf[k][j] for k in range(L)) + cf[j] - af[j])
    for i in range(L):
        r += abs(sum(Ef[i][k]*Uf[k][j] for k in range(L)) - Mf[i][j])
    residual.append(r)

# Standard conservative dot-product roundoff bounds, using two operations per term.
unit_roundoff = F(1, 2**53)
def gamma(n):
    return n*unit_roundoff / (1 - n*unit_roundoff)

g_init = gamma(2*L+2)
g_rec = gamma(2*H+2)
q_abs_bound = [
    sum(abs(Ef[i][k]) for i in range(L)) + abs(of[k])
    for k in range(L)
]
q_error_bound = [g_init*v for v in q_abs_bound]
init_error_bound = []
for j in range(H):
    propagated_q_error = sum(q_error_bound[k]*abs(Uf[k][j]) for k in range(L))
    arithmetic_bound = g_init * (
        sum((q_abs_bound[k]+q_error_bound[k])*abs(Uf[k][j]) for k in range(L))
        + abs(cf[j])
    )
    init_error_bound.append(residual[j] + propagated_q_error + arithmetic_bound)

# Grouped error-radius induction:
# e_state bounds l1 error in A,B; e_bit bounds each queue-coordinate error.
# The inactive branch has ideal preactivation <= -1 and remains exactly zero.
# Row-stochastic transitions do not amplify l1 state error in the active branch.
e_state = sum(init_error_bound[:2*S])
e_bit = max(init_error_bound[2*S:])
max_inactive_perturbation = F(0)
for _ in range(L-1):
    rounding_per_state_unit = g_rec * (5 + e_state + 2*e_bit)
    inactive_perturbation = e_state + 2*e_bit + rounding_per_state_unit
    assert inactive_perturbation < 1
    max_inactive_perturbation = max(max_inactive_perturbation, inactive_perturbation)
    next_state_bound = e_state + 2*S*e_bit + S*rounding_per_state_unit
    next_bit_bound = e_bit + g_rec*(1 + e_bit)
    e_state, e_bit = next_state_bound, next_bit_bound

output_error_bound = e_state + g_rec*(1 + e_state)
assert output_error_bound < F(1, 10**7)
certificate = {
    "max_initial_affine_residual_bound": float(max(residual)),
    "max_inactive_branch_perturbation_bound": float(max_inactive_perturbation),
    "uniform_output_error_bound": float(output_error_bound),
    "network_evaluations_performed": 0,
}
with open("/work/construction_certificate.json", "w") as f:
    json.dump(certificate, f, indent=2)
print("Construct-and-bound certificate:", json.dumps(certificate, indent=2))
print("Saved /work/answer.npz")
print("Shapes:", {k: v.shape for k, v in dict(U=U, c=c, W=RW, b=b, V=V, d=d).items()})
