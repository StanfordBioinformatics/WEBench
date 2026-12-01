# WHY: Compile the automaton algebraically and certify arithmetic bounds over the whole Boolean domain; no network is run.
import numpy as np
import sympy as sp
from fractions import Fraction
from pathlib import Path

E = np.asarray(W["encoding"])
offset = np.asarray(W["offset"])
T0 = np.asarray(W["transition_zero"])
T1 = np.asarray(W["transition_one"])
initial = np.asarray(W["initial"])
accept = np.asarray(W["accept"])

for T in (T0, T1):
    assert np.all((T == 0) | (T == 1))
    assert np.all(T.sum(axis=1) == 1)
assert np.all((initial == 0) | (initial == 1)) and initial.sum() == 1
assert np.all((accept == 0) | (accept == 1))
assert np.all(8 * E == np.rint(8 * E))
assert np.all(8 * offset == np.rint(8 * offset))

# E = M/8. With K = |det(M)| M^{-1}, E(8K) = D I.
M = sp.Matrix([[int(8 * E[i, j]) for j in range(12)] for i in range(12)])
offset8 = [int(8 * z) for z in offset]
determinant = int(M.det())
assert determinant != 0
D = abs(determinant)
K = D * M.inv()
assert all(z.q == 1 for z in K)
assert M * K == D * sp.eye(12)
decoder = 8 * K
decoder_bias = -sp.Matrix([offset8]) * K

# Bound every decoder product and partial sum using exact integer intervals.
lower8 = [
    offset8[j] + sum(min(int(M[i, j]), 0) for i in range(12))
    for j in range(12)
]
upper8 = [
    offset8[j] + sum(max(int(M[i, j]), 0) for i in range(12))
    for j in range(12)
]
q_abs8 = [max(abs(lo), abs(hi)) for lo, hi in zip(lower8, upper8)]
decoder_bounds = [
    sum(q_abs8[i] * abs(int(K[i, j])) for i in range(12))
    + abs(int(decoder_bias[0, j]))
    for j in range(12)
]
coefficient_bound = max(
    D,
    max(abs(int(z)) for z in decoder),
    max(abs(int(z)) for z in decoder_bias),
)
assert coefficient_bound < 2**53
assert max(decoder_bounds) < 2**53

# Layout: A[0:12], B[12:24], S[24:31], Z[31:38], O[38:45].
A = np.arange(0, 12)
B = np.arange(12, 24)
S = np.arange(24, 31)
Z = np.arange(31, 38)
O = np.arange(38, 45)

U = np.zeros((12, 45), dtype=np.float64)
c = np.zeros(45, dtype=np.float64)
R = np.zeros((45, 45), dtype=np.float64)
b = np.zeros(45, dtype=np.float64)
V = np.zeros((45, 1), dtype=np.float64)
d = np.zeros(1, dtype=np.float64)

U[:, A] = np.array(decoder.tolist(), dtype=np.float64)
c[A] = np.array(decoder_bias.tolist(), dtype=np.float64).reshape(12)
c[S] = D * initial

# B' = A; A' = left_shift(B), padded with zero.
R[A, B] = 1.0
R[B[1:], A[:-1]] = 1.0

# S' = Z T0 + O T1.
R[np.ix_(Z, S)] = T0
R[np.ix_(O, S)] = T1

# Z_i' = ReLU(S_i - A_0).
# O_i' = ReLU(S_i + A_0 - D).
R[S, Z] = 1.0
R[A[0], Z] = -1.0
R[S, O] = 1.0
R[A[0], O] = 1.0
b[O] = -float(D)

recurrence_bound = max(
    D * sum(abs(int(R[i, j])) for i in range(45)) + abs(int(b[j]))
    for j in range(45)
)
assert recurrence_bound < 2**53

inverse_scale = float(1.0 / float(D))
V[S, 0] = accept * inverse_scale

# The invariant gives exactly one nonzero state coordinate, equal to D.
# Thus only the reciprocal coefficient and one output multiplication round.
normalization_error = abs(D * Fraction.from_float(inverse_scale) - 1)
unit_roundoff = Fraction(1, 2**53)
output_error_bound = normalization_error + unit_roundoff * (1 + normalization_error)
assert output_error_bound < Fraction(1, 10**7)

params = dict(U=U, c=c, W=R, b=b, V=V, d=d)
expected_shapes = {
    "U": (12, 45), "c": (45,), "W": (45, 45),
    "b": (45,), "V": (45, 1), "d": (1,)
}
for name, value in params.items():
    assert value.shape == expected_shapes[name]
    assert value.dtype == np.float64
    assert np.isfinite(value).all()
np.savez("/work/answer.npz", **params)

report = (
    f"Scale D: {D}\n"
    f"Largest integer coefficient: {coefficient_bound}\n"
    f"Decoder absolute-sum bound: {max(decoder_bounds)}\n"
    f"Recurrence absolute-sum bound: {recurrence_bound}\n"
    f"Exact-integer limit: {2**53}\n"
    f"Readout normalization error: {float(normalization_error):.17g}\n"
    f"Certified output error bound: {float(output_error_bound):.17g}\n"
    "No networks or input-specific activations were evaluated.\n"
)
Path("/work/arithmetic_certificate.txt").write_text(report)
print(report)
print("Wrote /work/answer.npz")
