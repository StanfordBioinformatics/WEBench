# WHY: Build-and-bound: compile the stated circuit and certify uniform numerical margins using weight algebra only.
import numpy as np
from fractions import Fraction as F
import json

src = np.load("/work/source.npz")
T0 = np.asarray(src["transition_zero"], dtype=np.float64)
T1 = np.asarray(src["transition_one"], dtype=np.float64)
initial = np.asarray(src["initial"], dtype=np.float64)
accept = np.asarray(src["accept"], dtype=np.float64)
E = np.asarray(src["encoding"], dtype=np.float64)
offset = np.asarray(src["offset"], dtype=np.float64)

for T in (T0, T1):
    assert np.all((T == 0) | (T == 1))
    assert np.all(T.sum(axis=1) == 1)
assert np.all((initial == 0) | (initial == 1)) and initial.sum() == 1
assert np.all((accept == 0) | (accept == 1))

S = slice(0, 14)
G0 = slice(14, 28)
G1 = slice(28, 42)
R0 = 42
P = 73
eps = 1.0 / 128.0
threshold = 1.0 / 4.0

A = np.linalg.solve(E, np.eye(16))
U = np.zeros((16, 74), dtype=np.float64)
c = np.zeros(74, dtype=np.float64)
Wr = np.zeros((74, 74), dtype=np.float64)
b = np.zeros(74, dtype=np.float64)
V = np.zeros((74, 1), dtype=np.float64)
d = np.zeros(1, dtype=np.float64)

# Initial scaled state; initially both gate blocks are zero.
c[S] = 0.5 * initial

# Register: decoded bit 1, zero, decoded bit 2, ..., zero, decoded bit 16.
decoded_columns = R0 + 2 * np.arange(16)
U[:, decoded_columns] = A
c[decoded_columns] = -(offset @ A) - eps

# Gate half-step:
# G0_i = relu(S_i - R_first), G1_i = relu(S_i + R_first - 1).
Wr[S, G0] = np.eye(14)
Wr[S, G1] = np.eye(14)
Wr[R0, G0] = -1.0
Wr[R0, G1] = 1.0
b[G1] = -1.0

# Transition half-step.
Wr[G0, S] = T0
Wr[G1, S] = T1

# Shift all 31 register units left by one per recurrent step.
for j in range(30):
    Wr[R0 + j + 1, R0 + j] = 1.0

# P clips accepted mass at threshold; it has no recurrent outgoing edges.
Wr[G0, P] = T0 @ accept
Wr[G1, P] = T1 @ accept
b[P] = -threshold
V[S, 0] = accept / threshold
V[P, 0] = -1.0 / threshold

weights = dict(U=U, c=c, W=Wr, b=b, V=V, d=d)
assert all(v.dtype == np.float64 and np.isfinite(v).all() for v in weights.values())
assert sum(v.size for v in weights.values()) == 6883
np.savez("/work/answer.npz", **weights)

# Exact rational bounds for the affine decoding residual on the entire cube.
# This does not evaluate a network or enumerate any input.
EF = [[F(float(v)) for v in row] for row in E]
AF = [[F(float(v)) for v in row] for row in A]
of = [F(float(v)) for v in offset]
cf = [F(float(v)) for v in c[decoded_columns]]
epsilon = F(1, 128)

residual_bounds = []
for j in range(16):
    residual_column = [
        sum(EF[i][k] * AF[k][j] for k in range(16)) - F(int(i == j))
        for i in range(16)
    ]
    constant = sum(of[k] * AF[k][j] for k in range(16)) + cf[j] + epsilon
    lo = constant + sum(min(v, F(0)) for v in residual_column)
    hi = constant + sum(max(v, F(0)) for v in residual_column)
    residual_bounds.append(max(abs(lo), abs(hi)))

# Conservative floating-point error bounds: gamma_64 exceeds the operation
# count of either 16-term affine calculation.
unit_roundoff = F(1, 2**53)
gamma = 64 * unit_roundoff / (1 - 64 * unit_roundoff)
q_abs = [
    sum(abs(EF[i][j]) for i in range(16)) + abs(of[j])
    for j in range(16)
]
q_error = [gamma * v for v in q_abs]
decode_bounds = []
for j in range(16):
    propagated = sum(q_error[k] * abs(AF[k][j]) for k in range(16))
    affine_roundoff = gamma * (
        sum((q_abs[k] + q_error[k]) * abs(AF[k][j]) for k in range(16))
        + abs(cf[j])
    )
    decode_bounds.append(residual_bounds[j] + propagated + affine_roundoff)

delta = max(decode_bounds)
gate_roundoff = 3 * gamma
minimum_mass = F(1, 2) - 16 * (epsilon + delta + gate_roundoff)

assert delta < epsilon / 2
assert epsilon > delta + gate_roundoff
assert minimum_mass > F(1, 4)
assert 1 - epsilon - delta > F(1, 2) + gate_roundoff

# Thus zero bits initialize to exactly zero; one-bit signals lie strictly
# below one and above 1/2. Only the correct gate coordinate can be positive.
# State mass stays in [minimum_mass, 1/2].
# At step 32, P = relu(accepted_mass - 1/4).
# For accepted mass in this interval, subtracting 1/4 is exact by Sterbenz;
# the readout 4*accepted_mass - 4*P is exactly one (otherwise exactly zero).

certificate = {
    "exact_affine_residual_bound": float(max(residual_bounds)),
    "uniform_decode_error_bound": float(delta),
    "gate_roundoff_bound": float(gate_roundoff),
    "minimum_final_state_mass": float(minimum_mass),
    "maximum_state_mass": 0.5,
    "output_threshold": threshold,
    "parameter_count": sum(v.size for v in weights.values()),
    "network_evaluations": 0,
}
with open("/work/certificate.json", "w") as f:
    json.dump(certificate, f, indent=2)
print(json.dumps(certificate, indent=2))
print("Saved /work/answer.npz")
