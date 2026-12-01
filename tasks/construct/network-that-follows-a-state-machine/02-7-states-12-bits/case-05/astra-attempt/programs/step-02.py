# WHY: Construct the stated two-step automaton circuit and propagate exact-rational
# uniform error bounds over the entire domain; this does not run the network.
import numpy as np
from fractions import Fraction as F
import json

p = np.load("/work/program_copy.npz")
T0, T1 = p["transition_zero"], p["transition_one"]
initial, accept = p["initial"], p["accept"]
E, offset = p["encoding"], p["offset"]

for T in (T0, T1):
    assert np.all((T == 0) | (T == 1))
    assert np.all(T.sum(axis=1) == 1)
assert np.all((initial == 0) | (initial == 1)) and initial.sum() == 1
assert np.all((accept == 0) | (accept == 1))

A = np.arange(0, 12)
B = np.arange(12, 24)
S = np.arange(24, 31)
G0 = np.arange(31, 38)
G1 = np.arange(38, 45)

U = np.zeros((12, 45), dtype=np.float64)
c = np.zeros(45, dtype=np.float64)
R = np.zeros((45, 45), dtype=np.float64)
b = np.zeros(45, dtype=np.float64)
V = np.zeros((45, 1), dtype=np.float64)
d = np.zeros(1, dtype=np.float64)

D = np.linalg.solve(E, np.eye(12))
U[:, A] = D
c[A] = -(offset @ D)
c[S] = initial

# A' = B; B' = left_shift(A), with zero appended.
R[B, A] = 1
R[A[1:], B[:-1]] = 1

# S' = G0 T0 + G1 T1.
R[np.ix_(G0, S)] = T0
R[np.ix_(G1, S)] = T1

# G0' = ReLU(S - A[0]); G1' = ReLU(S + A[0] - 1).
R[S, G0] = 1
R[S, G1] = 1
R[A[0], G0] = -1
R[A[0], G1] = 1
b[G1] = -1
V[S, 0] = accept

# The supplied encoding is dyadic. Its arithmetic on Boolean inputs is exact:
# every partial sum is a multiple of 1/8 with a small integer numerator.
assert np.all(E * 8 == np.rint(E * 8))
assert np.all(offset * 8 == np.rint(offset * 8))
for j in range(12):
    numerator_bound = sum(abs(int(E[i, j] * 8)) for i in range(12))
    numerator_bound += abs(int(offset[j] * 8))
    assert numerator_bound < 2**53

Ef = [[F(float(E[i, j])) for j in range(12)] for i in range(12)]
Df = [[F(float(D[i, j])) for j in range(12)] for i in range(12)]
of = [F(float(v)) for v in offset]
cf = [F(float(c[j])) for j in A]

# Exact interval magnitudes for each encoded coordinate over the whole cube.
q_magnitude = []
for j in range(12):
    lower = of[j] + sum((min(Ef[i][j], F(0)) for i in range(12)), F(0))
    upper = of[j] + sum((max(Ef[i][j], F(0)) for i in range(12)), F(0))
    q_magnitude.append(max(abs(lower), abs(upper)))

# A conservative 128-operation IEEE float64 rounding margin per affine layer.
gamma = F(128, 2**53 - 128)
error_bounds = [F(0) for _ in range(45)]
residual_bounds = []

for j in range(12):
    linear_residual = F(0)
    for i in range(12):
        entry = sum((Ef[i][k] * Df[k][j] for k in range(12)), F(0))
        entry -= int(i == j)
        linear_residual += abs(entry)
    constant_residual = sum((of[k] * Df[k][j] for k in range(12)), F(0)) + cf[j]
    residual = linear_residual + abs(constant_residual)
    magnitude = sum((q_magnitude[k] * abs(Df[k][j]) for k in range(12)), F(0))
    magnitude += abs(cf[j])
    error_bounds[j] = residual + gamma * magnitude
    residual_bounds.append(residual)

initial_bound = max(error_bounds)

# In the ideal circuit every hidden coordinate is in [0,1].
# ReLU is 1-Lipschitz. Propagate only uniform errors and magnitude bounds,
# never activations or outputs for a particular input.
assert np.all(np.isin(R, [-1.0, 0.0, 1.0]))
sources = [np.flatnonzero(R[:, j]).tolist() for j in range(45)]
for _ in range(24):
    next_bounds = []
    for j in range(45):
        propagated = sum((error_bounds[i] for i in sources[j]), F(0))
        magnitude = F(len(sources[j])) + propagated + F(float(abs(b[j])))
        next_bounds.append(propagated + gamma * magnitude)
    error_bounds = next_bounds

output_sources = np.flatnonzero(V[:, 0]).tolist()
assert np.all(np.isin(V, [0.0, 1.0]))
propagated_output = sum((error_bounds[i] for i in output_sources), F(0))
output_bound = propagated_output + gamma * (len(output_sources) + propagated_output)
assert output_bound < F(1, 10**7)

np.savez("/work/answer.npz", U=U, c=c, W=R, b=b, V=V, d=d)
report = {
    "construction": "two-step shift-register and DFA branch circuit",
    "initial_uniform_error_bound": float(initial_bound),
    "final_uniform_output_error_bound": float(output_bound),
    "bound_is_below_1e-7": True,
    "network_evaluations": 0,
}
with open("/work/certificate.json", "w") as f:
    json.dump(report, f, indent=2)
print(json.dumps(report, indent=2))
print("Tensor shapes:", {k: v.shape for k, v in dict(U=U, c=c, W=R, b=b, V=V, d=d).items()})
print("Parameter count:", sum(a.size for a in (U, c, R, b, V, d)))
