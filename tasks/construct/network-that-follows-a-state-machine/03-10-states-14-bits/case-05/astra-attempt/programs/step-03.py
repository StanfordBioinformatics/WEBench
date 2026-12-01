# WHY: Compile the stated two-step circuit directly from the program, then
# certify a uniform floating-point error bound without evaluating any input.
import numpy as np
from fractions import Fraction as F
import json

T0 = np.asarray(W["transition_zero"])
T1 = np.asarray(W["transition_one"])
initial = np.asarray(W["initial"])
accept = np.asarray(W["accept"])
E = np.asarray(W["encoding"])
offset = np.asarray(W["offset"])

for T in (T0, T1):
    assert np.all((T == 0) | (T == 1))
    assert np.all(T.sum(axis=1) == 1)
assert np.all((initial == 0) | (initial == 1)) and initial.sum() == 1
assert np.all((accept == 0) | (accept == 1))

# Hidden layout: r[0:28], s[28:38], z[38:48], o[48:58].
U = np.zeros((14, 58), dtype=np.float64)
c = np.zeros(58, dtype=np.float64)
R = np.zeros((58, 58), dtype=np.float64)
b = np.zeros(58, dtype=np.float64)
V = np.zeros((58, 1), dtype=np.float64)
d = np.zeros(1, dtype=np.float64)

decoder = np.linalg.solve(E, np.eye(14))
bit_slots = np.arange(0, 28, 2)
U[:, bit_slots] = decoder
c[bit_slots] = -offset @ decoder
c[28:38] = initial

# r'_j = r_{j+1}; the last register becomes zero.
for j in range(27):
    R[j + 1, j] = 1.0

# s' = z T0 + o T1.
R[38:48, 28:38] = T0
R[48:58, 28:38] = T1

# z' = ReLU(s - 2 r_0), o' = ReLU(s + 2 r_0 - 2).
R[28:38, 38:48] = np.eye(10)
R[28:38, 48:58] = np.eye(10)
R[0, 38:48] = -2.0
R[0, 48:58] = 2.0
b[48:58] = -2.0
V[28:38, 0] = accept

np.savez("/work/answer.npz", U=U, c=c, W=R, b=b, V=V, d=d)

# Exact rational analysis of the stored float64 decoder coefficients.
rat = lambda x: F(float(x))
Er = [[rat(E[i, k]) for k in range(14)] for i in range(14)]
offr = [rat(v) for v in offset]
Dr = [[rat(decoder[k, j]) for j in range(14)] for k in range(14)]
qbound = []
for k in range(14):
    lo = offr[k] + sum(min(F(0), Er[i][k]) for i in range(14))
    hi = offr[k] + sum(max(F(0), Er[i][k]) for i in range(14))
    qbound.append(max(abs(lo), abs(hi)))

# The supplied E and offset are dyadic, and q is computed exactly on the cube.
assert np.all(E * 16 == np.rint(E * 16))
assert np.all(offset * 16 == np.rint(offset * 16))
assert max(qbound) < 16

unit_roundoff = F(1, 2**53)
gamma = 120 * unit_roundoff / (1 - 120 * unit_roundoff)
affine_errors = []
register_errors = []
for j in range(14):
    residuals = [
        sum(Er[i][k] * Dr[k][j] for k in range(14)) - int(i == j)
        for i in range(14)
    ]
    constant_residual = (
        sum(offr[k] * Dr[k][j] for k in range(14))
        + rat(c[2*j])
    )
    affine_error = sum(abs(v) for v in residuals) + abs(constant_residual)
    magnitude_bound = (
        sum(qbound[k] * abs(Dr[k][j]) for k in range(14))
        + abs(rat(c[2*j]))
    )
    affine_errors.append(affine_error)
    register_errors.append(affine_error + gamma * magnitude_bound)

eta = max(register_errors)
assert eta < F(1, 10**7)

# For each symbol, the incorrect branch remains strictly inactive.
# The selected gate contributes at most 20*eta + 10*rho in L1 error.
# Row-stochastic transition matrices do not increase exact L1 error.
rho = 6 * gamma
delta = 20 * eta + 10 * rho
state_error = F(0)
for _ in range(14):
    assert state_error + 2*eta < 1
    assert state_error + 2*eta + rho < 1
    state_error = (1 + gamma) * (state_error + delta) + gamma
    assert state_error < F(1, 10**7)

output_error = state_error + gamma * (1 + state_error)
assert output_error < F(1, 10**7)

upper_float = lambda v: float(np.nextafter(float(v), np.inf))
certificate = {
    "max_exact_affine_residual_bound": upper_float(max(affine_errors)),
    "max_register_error_bound": upper_float(eta),
    "uniform_final_state_L1_error_bound": upper_float(state_error),
    "uniform_output_error_bound": upper_float(output_error),
    "recurrence_steps": 28,
    "layout": {
        "0:28": "interleaved bit shift register",
        "28:38": "automaton state",
        "38:48": "zero-bit gate",
        "48:58": "one-bit gate"
    }
}
with open("/work/certificate.json", "w") as f:
    json.dump(certificate, f, indent=2)
print(json.dumps(certificate, indent=2))
print("Saved /work/answer.npz; no network was run.")
