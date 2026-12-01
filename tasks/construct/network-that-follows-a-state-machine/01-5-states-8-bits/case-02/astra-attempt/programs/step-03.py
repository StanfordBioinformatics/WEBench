# WHY: construction_and_bound — compile the stated circuit and bound its numerical error algebraically over the full domain.
import numpy as np
import sympy as sp
import json

src = np.load("/work/source_arrays.npz")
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

# Layout, using zero-based indices:
# A: 0..7, B: 8..15, S: 16..20, G0: 21..25, G1: 26..30.
A = np.arange(0, 8)
B = np.arange(8, 16)
S = np.arange(16, 21)
G0 = np.arange(21, 26)
G1 = np.arange(26, 31)

U = np.zeros((8, 31), dtype=np.float64)
c = np.zeros(31, dtype=np.float64)
R = np.zeros((31, 31), dtype=np.float64)
b = np.zeros(31, dtype=np.float64)
V = np.zeros((31, 1), dtype=np.float64)
d = np.zeros(1, dtype=np.float64)

D = np.linalg.solve(E, np.eye(8, dtype=np.float64))
U[:, A] = D
c[A] = -offset @ D
c[S] = initial

# B' = A; A' = (B_1, ..., B_7, 0).
R[A, B] = 1.0
R[B[1:], A[:-1]] = 1.0

# S' = G0 @ T0 + G1 @ T1.
R[np.ix_(G0, S)] = T0
R[np.ix_(G1, S)] = T1

# G0' = ReLU(S - A_0); G1' = ReLU(S + A_0 - 1).
R[S, G0] = 1.0
R[A[0], G0] = -1.0
R[S, G1] = 1.0
R[A[0], G1] = 1.0
b[G1] = -1.0
V[S, 0] = accept

np.savez("/work/answer.npz", U=U, c=c, W=R, b=b, V=V, d=d)

# Exact rational audit of stored float64 coefficients, not a network evaluation.
Er = sp.Matrix(8, 8, lambda i, j: sp.Rational(float(E[i, j])))
Dr = sp.Matrix(8, 8, lambda i, j: sp.Rational(float(D[i, j])))
orow = sp.Matrix(1, 8, lambda i, j: sp.Rational(float(offset[j])))
crow = sp.Matrix(1, 8, lambda i, j: sp.Rational(float(c[A[j]])))
residual_matrix = Er * Dr - sp.eye(8)
residual_offset = orow * Dr + crow

# Supremum bound for affine recovery error on x in [0,1]^8.
rho = max(
    sum(abs(residual_matrix[i, j]) for i in range(8))
    + abs(residual_offset[0, j])
    for j in range(8)
)
qbound = [
    abs(orow[0, j]) + sum(abs(Er[i, j]) for i in range(8))
    for j in range(8)
]
magnitude = max(
    sum(qbound[i] * abs(Dr[i, j]) for i in range(8)) + abs(crow[0, j])
    for j in range(8)
)
gamma = sp.Rational(32, 2**53 - 32)
bit_error = rho + gamma * (2 + gamma) * magnitude

# Copies and shifts are exact. Inactive blocks remain exactly zero.
# If state L1 error is e<1 and bit error<1, gate magnitudes are <4.
# Gate selection contributes at most 2e + 10*bit_error + 50*gamma.
# Transition summation contributes at most another 200*gamma.
# Thus e_next <= 2e + 10*bit_error + 250*gamma, starting at e=0.
state_error = (2**8 - 1) * (10 * bit_error + 250 * gamma)
output_error = state_error + 10 * gamma
assert bit_error < 1 and state_error < 1
assert output_error < sp.Rational(1, 10**7)

audit = {
    "affine_coefficient_residual_bound": float(rho),
    "uniform_bit_error_bound": float(bit_error),
    "uniform_output_error_bound": float(output_error),
    "behavioral_tests_run": False,
}
with open("/work/construction_audit.json", "w") as f:
    json.dump(audit, f, indent=2)

print(json.dumps(audit, indent=2))
with np.load("/work/answer.npz") as answer:
    print("Submission tensors:", {k: (answer[k].shape, str(answer[k].dtype)) for k in answer.files})
    print("Parameter count:", sum(answer[k].size for k in answer.files))
