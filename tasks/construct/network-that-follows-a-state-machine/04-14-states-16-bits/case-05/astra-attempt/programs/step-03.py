# WHY: Compile the stated circuit directly from supplied weights and bound its
# error uniformly over the Boolean cube, without evaluating any network inputs.
import numpy as np
import sympy as sp
import json

src = np.load("/work/supplied_arrays.npz")
T0, T1 = src["transition_zero"], src["transition_one"]
initial, accept = src["initial"], src["accept"]
E, offset = src["encoding"], src["offset"]
for T in [T0, T1]:
    assert np.all((T == 0) | (T == 1))
    assert np.all(T.sum(axis=1) == 1)
assert np.all((initial == 0) | (initial == 1)) and initial.sum() == 1
assert np.all((accept == 0) | (accept == 1))

def rational_matrix(a):
    a = np.asarray(a)
    return sp.Matrix([[sp.Rational(float(v)) for v in row] for row in a])

Eq = rational_matrix(E)
oq = rational_matrix(offset[None, :])
D = np.array(Eq.inv().tolist(), dtype=np.float64)
Dq = rational_matrix(D)
cbits = np.array([float(-v) for v in oq * Dq], dtype=np.float64)

S = slice(0, 14)
B0 = slice(14, 28)
B1 = slice(28, 42)
P = slice(42, 58)
R = slice(58, 74)

U = np.zeros((16, 74), dtype=np.float64)
c = np.zeros(74, dtype=np.float64)
A = np.zeros((74, 74), dtype=np.float64)
b = np.zeros(74, dtype=np.float64)
V = np.zeros((74, 1), dtype=np.float64)
d = np.zeros(1, dtype=np.float64)

U[:, P] = D
c[S] = initial
c[P] = cbits

A[B0, S] = T0
A[B1, S] = T1
A[S, B0] = np.eye(14)
A[S, B1] = np.eye(14)
A[P.start, B0] = -2.0
A[P.start, B1] = 2.0
b[B1] = -2.0
A[R, P] = np.eye(16)
A[P.start + 1:P.stop, R.start:R.stop - 1] = np.eye(15)
V[S, 0] = accept

np.savez("/work/answer.npz", U=U, c=c, W=A, b=b, V=V, d=d)

# Exact rational bounds on affine-decoding residuals of the stored float64 weights.
residual = Eq * Dq - sp.eye(16)
bias_residual = oq * Dq + rational_matrix(cbits[None, :])
q_abs_bounds = []
for j in range(16):
    lo = oq[0, j] + sum(min(sp.Integer(0), Eq[i, j]) for i in range(16))
    hi = oq[0, j] + sum(max(sp.Integer(0), Eq[i, j]) for i in range(16))
    q_abs_bounds.append(max(abs(lo), abs(hi)))

# Encoding is exact in float64: binary products and small multiples of 1/16.
assert np.all(E * 16 == np.rint(E * 16))
assert np.all(offset * 16 == np.rint(offset * 16))
assert max(q_abs_bounds) < 1024

gamma_init = sp.Rational(64, 2**53 - 64)
decode_bounds = []
for j in range(16):
    algebraic = sum(abs(residual[i, j]) for i in range(16)) + abs(bias_residual[0, j])
    scale = sum(q_abs_bounds[i] * abs(Dq[i, j]) for i in range(16))
    scale += abs(sp.Rational(float(cbits[j])))
    decode_bounds.append(algebraic + gamma_init * scale)
epsilon = max(decode_bounds)

# Uniform two-step error induction. Wrong branches stay strictly negative.
# Copy-only shift registers and the inactive alternating phase are exact.
gamma_recur = sp.Rational(256, 2**53 - 256)
error = sp.Integer(0)
state_bounds = []
for k in range(16):
    gate_rounding = gamma_recur * (5 + error + 2 * epsilon)
    assert error + 2 * epsilon + gate_rounding < 1
    branch_error = error + 14 * (2 * epsilon + gate_rounding)
    error = branch_error + gamma_recur * (1 + branch_error)
    state_bounds.append(float(error))
output_bound = error + gamma_recur * (1 + error)
assert output_bound < sp.Rational(1, 10**7)

report = {
    "encoding_condition": float(np.linalg.cond(E)),
    "uniform_decode_error_bound": float(epsilon),
    "state_l1_error_bounds_after_each_bit": state_bounds,
    "uniform_output_error_bound": float(output_bound),
    "parameter_count": int(sum(z.size for z in [U, c, A, b, V, d])),
}
with open("/work/analytic_bounds.json", "w") as f:
    json.dump(report, f, indent=2)
print(json.dumps(report, indent=2))

# Predetermined EXECUTE probes only; no network or reference outputs are computed.
probes = np.zeros((16, 16), dtype=np.float64)
probes[1] = 1
probes[2] = np.arange(16) % 2
probes[3] = 1 - probes[2]
probes[4, 0] = 1
probes[5, -1] = 1
probes[6] = 1 - probes[4]
probes[7] = 1 - probes[5]
probes[8, :8] = 1
probes[9, 8:] = 1
probes[10] = (np.arange(16) // 2) % 2
probes[11] = 1 - probes[10]
probes[12] = (np.arange(16) % 3 == 0)
probes[13] = 1 - probes[12]
probes[14] = (np.arange(16) % 5 < 2)
probes[15] = 1 - probes[14]
np.save("/work/probe_inputs.npy", probes)
print("Saved /work/answer.npz and 16 predetermined EXECUTE probes.")
