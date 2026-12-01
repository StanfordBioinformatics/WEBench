# WHY: Build the stated two-phase automaton circuit and certify its input decoding
# uniformly over the Boolean cube, using only weight arithmetic—not network execution.
# Block name: BuildAndCertificate.
import numpy as np
from pathlib import Path

src = np.load("/work/supplied_arrays.npz")
E = src["encoding"]
o = src["offset"]
T0 = src["transition_zero"]
T1 = src["transition_one"]
initial = src["initial"]
accept = src["accept"]

for T in (T0, T1):
    assert np.all((T == 0) | (T == 1))
    assert np.all(T.sum(axis=1) == 1)
assert np.all((initial == 0) | (initial == 1)) and initial.sum() == 1
assert np.all((accept == 0) | (accept == 1))

# Dyadic approximation to the inverse; its accuracy is certified below.
p = 20
K = np.rint(np.linalg.inv(E) * (2**p)).astype(np.int64)
E16 = np.rint(16 * E).astype(np.int64)
o16 = np.rint(16 * o).astype(np.int64)
assert np.array_equal(E16.astype(np.float64) / 16, E)
assert np.array_equal(o16.astype(np.float64) / 16, o)

# z = (x E + o) @ (2 K / 2**p) + c_A.
# Its exact difference from 2x-1 is x @ residual / 2**(p+3).
den = 2**(p + 3)
residual = E16 @ K - (2**(p + 4)) * np.eye(16, dtype=np.int64)
error_numer = np.abs(residual).sum(axis=0)
rho = float(error_numer.max()) / den
assert rho < 0.25

bias_numer = -den - o16 @ K

# Bound all intermediate integer numerators in initialization.
# With these dyadic operands, a bound below 2**53 guarantees exact float64
# products and sums, regardless of summation order.
q16_abs_bound = np.abs(E16).sum(axis=0) + np.abs(o16)
init_numer_bound = q16_abs_bound @ np.abs(K) + np.abs(bias_numer)
assert int(q16_abs_bound.max()) < 2**53
assert int(init_numer_bound.max()) < 2**53
gate_numer_bound = den + 4 * (den + int(error_numer.max()))
assert gate_numer_bound < 2**53

# Hidden layout: A[0:16], B[16:32], S[32:52],
# G0[52:72], G1[72:92].
A = slice(0, 16)
B = slice(16, 32)
S = slice(32, 52)
G0 = slice(52, 72)
G1 = slice(72, 92)

U = np.zeros((16, 92), dtype=np.float64)
c = np.zeros(92, dtype=np.float64)
R = np.zeros((92, 92), dtype=np.float64)
b = np.zeros(92, dtype=np.float64)
V = np.zeros((92, 1), dtype=np.float64)
d = np.zeros(1, dtype=np.float64)

# Initialize A=ReLU(z), B=ReLU(-z), S=initial, G0=G1=0.
U[:, A] = np.ldexp(K.astype(np.float64), 1 - p)
U[:, B] = -U[:, A]
c[A] = np.ldexp(bias_numer.astype(np.float64), -(p + 3))
c[B] = -c[A]
c[S] = initial

# A' = B; B' = left_shift(A), with zero padding.
R[B, A] = np.eye(16, dtype=np.float64)
for j in range(15):
    R[1 + j, 16 + j] = 1.0

# S' = G0 T0 + G1 T1.
R[G0, S] = T0
R[G1, S] = T1

# G0' = ReLU(S - 4*A[0]); G1' = ReLU(S - 4*B[0]).
R[S, G0] = np.eye(20, dtype=np.float64)
R[S, G1] = np.eye(20, dtype=np.float64)
R[0, G0] = -4.0
R[16, G1] = -4.0

# After 32 recurrent steps, S is the final one-hot state.
V[S, 0] = accept

answer = dict(U=U, c=c, W=R, b=b, V=V, d=d)
expected_shapes = {
    "U": (16, 92), "c": (92,), "W": (92, 92),
    "b": (92,), "V": (92, 1), "d": (1,)
}
for name, arr in answer.items():
    assert arr.shape == expected_shapes[name]
    assert arr.dtype == np.float64 and np.isfinite(arr).all()
np.savez("/work/answer.npz", **answer)

report = (
    f"Uniform signed-decoder error bound: {rho:.17g}\n"
    f"Positive bit-rail lower bound: {1-rho:.17g}\n"
    f"Disabled-gate margin: {4*(1-rho)-1:.17g}\n"
    f"Largest initialization numerator bound: {int(init_numer_bound.max())}\n"
    f"Gate numerator bound: {gate_numer_bound}\n"
    f"Exact-float64 integer limit: {2**53}\n"
    "Construction uses 92 units and 32 recurrent steps.\n"
    "No network was evaluated in this block.\n"
)
Path("/work/construction_certificate.txt").write_text(report)
print(report)
print("Saved /work/answer.npz; bytes:", Path("/work/answer.npz").stat().st_size)
