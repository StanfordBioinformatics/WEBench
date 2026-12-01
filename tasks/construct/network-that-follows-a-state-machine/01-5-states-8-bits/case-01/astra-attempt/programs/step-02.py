# WHY: Compile the automaton algebraically and propagate input-independent
# floating-point error bounds. No network is evaluated on any input.
import numpy as np
from fractions import Fraction as F

load = lambda name: np.load("/work/source_" + name + ".npy")
T0, T1 = load("transition_zero"), load("transition_one")
initial, accept = load("initial"), load("accept")
E, offset = load("encoding"), load("offset")

assert np.all((T0 == 0) | (T0 == 1)) and np.all(T0.sum(axis=1) == 1)
assert np.all((T1 == 0) | (T1 == 1)) and np.all(T1.sum(axis=1) == 1)
assert np.all((initial == 0) | (initial == 1)) and initial.sum() == 1
assert np.all((accept == 0) | (accept == 1))

A, B = slice(0, 8), slice(8, 16)
S, G0, G1 = slice(16, 21), slice(21, 26), slice(26, 31)

U = np.zeros((8, 31), dtype=np.float64)
c = np.zeros(31, dtype=np.float64)
R = np.zeros((31, 31), dtype=np.float64)
b = np.zeros(31, dtype=np.float64)
V = np.zeros((31, 1), dtype=np.float64)
d = np.zeros(1, dtype=np.float64)

decoder = np.linalg.solve(E, np.eye(8))
U[:, A] = decoder
c[A] = -offset @ decoder
c[S] = initial

# B' = A; A' = left_shift(B), padded by zero.
R[A, B] = np.eye(8)
for i in range(7):
    R[8 + i + 1, i] = 1.0

# G0' = ReLU(S - A[0]); G1' = ReLU(S + A[0] - 1).
R[S, G0] = np.eye(5)
R[S, G1] = np.eye(5)
R[0, G0] = -1.0
R[0, G1] = 1.0
b[G1] = -1.0

# S' = G0 @ T0 + G1 @ T1.
R[G0, S] = T0
R[G1, S] = T1
V[S, 0] = accept

np.savez("/work/answer.npz", U=U, c=c, W=R, b=b, V=V, d=d)

# Exact rational analysis of the stored float64 initialization coefficients.
fq = lambda a: F.from_float(float(a))
Ef = [[fq(E[i, j]) for j in range(8)] for i in range(8)]
Uf = [[fq(U[i, j]) for j in range(31)] for i in range(8)]
of = [fq(v) for v in offset]
cf = [fq(v) for v in c]

# Encoding arithmetic is exact: all terms are small multiples of 1/8.
assert np.all(E * 8 == np.rint(E * 8))
assert np.all(offset * 8 == np.rint(offset * 8))
assert np.max(np.abs(offset) + np.abs(E).sum(axis=0)) < 16
qbound = []
for j in range(8):
    lo = of[j] + sum((min(F(0), Ef[i][j]) for i in range(8)), F(0))
    hi = of[j] + sum((max(F(0), Ef[i][j]) for i in range(8)), F(0))
    qbound.append(max(abs(lo), abs(hi)))

unit_roundoff = F(1, 2**53)
gamma = 64 * unit_roundoff / (1 - 64 * unit_roundoff)
err = [F(0) for _ in range(31)]
residual_bounds = []
for j in range(8):
    bias_residual = sum((of[k] * Uf[k][j] for k in range(8)), F(0)) + cf[j]
    affine_error = abs(bias_residual)
    for i in range(8):
        residual = sum((Ef[i][k] * Uf[k][j] for k in range(8)), F(0))
        residual -= F(int(i == j))
        affine_error += abs(residual)
    residual_bounds.append(affine_error)
    arithmetic_magnitude = sum(
        (qbound[k] * abs(Uf[k][j]) for k in range(8)), F(0)
    ) + abs(cf[j])
    err[j] = affine_error + gamma * arithmetic_magnitude

# The ideal symbolic circuit has every hidden coordinate in [0,1].
# ReLU is 1-Lipschitz. Propagate only error and arithmetic-magnitude bounds.
incoming = [
    [(i, fq(abs(R[i, j]))) for i in range(31) if R[i, j] != 0]
    for j in range(31)
]
initial_error_bound = max(err)
for _ in range(16):
    next_err = []
    for j in range(31):
        propagated = sum((weight * err[i] for i, weight in incoming[j]), F(0))
        magnitude = sum(
            (weight * (1 + err[i]) for i, weight in incoming[j]), F(0)
        ) + fq(abs(b[j]))
        next_err.append(propagated + gamma * magnitude)
    err = next_err

output_error = sum((err[i] * fq(abs(V[i, 0])) for i in range(31)), F(0))
output_magnitude = sum(
    ((1 + err[i]) * fq(abs(V[i, 0])) for i in range(31)), F(0)
) + fq(abs(d[0]))
output_error += gamma * output_magnitude

print("Encoding condition number:", np.linalg.cond(E))
print("Largest exact affine-decoding residual bound:", float(max(residual_bounds)))
print("Largest initialization error bound:", float(initial_error_bound))
print("Uniform final absolute-error bound:", float(output_error))
print("Parameter count:", sum(a.size for a in (U, c, R, b, V, d)))
assert output_error < F(1, 10**7)
print("Saved /work/answer.npz")
