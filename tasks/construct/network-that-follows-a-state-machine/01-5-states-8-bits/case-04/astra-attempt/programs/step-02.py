# WHY: Compile the supplied automaton by an explicit two-step ReLU circuit and certify its coefficient identities and numerical ranges; no network is run.
import numpy as np
import sympy as sp

E = np.asarray(W["encoding"], dtype=np.float64)
off = np.asarray(W["offset"], dtype=np.float64)
T0 = np.asarray(W["transition_zero"], dtype=np.float64)
T1 = np.asarray(W["transition_one"], dtype=np.float64)
initial = np.asarray(W["initial"], dtype=np.float64)
accept = np.asarray(W["accept"], dtype=np.float64)

for T in (T0, T1):
    assert np.all((T == 0) | (T == 1))
    assert np.all(T.sum(axis=1) == 1)
assert np.all((initial == 0) | (initial == 1)) and initial.sum() == 1
assert np.all((accept == 0) | (accept == 1))

A = np.rint(8 * E).astype(np.int64)
o8 = np.rint(8 * off).astype(np.int64)
assert np.array_equal(E, A / 8)
assert np.array_equal(off, o8 / 8)

As = sp.Matrix(A.tolist())
det = int(As.det())
assert det != 0
M = abs(det)
J = (1 if det > 0 else -1) * As.adjugate()
D = 8 * J
cc = -(sp.Matrix([o8.tolist()]) * J)
assert As * J == M * sp.eye(8)
assert sp.Matrix([o8.tolist()]) * D / 8 + cc == sp.zeros(1, 8)

# Layout: delay 0:16; state 16:21; zero gates 21:26; one gates 26:31.
U = np.zeros((8, 31), dtype=np.float64)
c = np.zeros(31, dtype=np.float64)
R = np.zeros((31, 31), dtype=np.float64)
b = np.zeros(31, dtype=np.float64)
V = np.zeros((31, 1), dtype=np.float64)
d = np.zeros(1, dtype=np.float64)

even_slots = 2 * np.arange(8)
U[:, even_slots] = np.array(D.tolist(), dtype=np.float64)
c[even_slots] = np.array(cc.tolist()[0], dtype=np.float64)
c[16:21] = M * initial

# Shift one slot per recurrent step; odd slots initially contain zero.
for k in range(15):
    R[k + 1, k] = 1.0

# Transition assembly and symbol selection.
R[21:26, 16:21] = T0
R[26:31, 16:21] = T1
for i in range(5):
    R[16 + i, 21 + i] = 1.0
    R[0, 21 + i] = -1.0
    R[16 + i, 26 + i] = 1.0
    R[0, 26 + i] = 1.0
    b[26 + i] = -M

V[16:21, 0] = accept / M

# Domain-wide arithmetic bounds, not evaluations at input points.
q8_bound = [
    abs(int(o8[j])) + sum(abs(int(A[i, j])) for i in range(8))
    for j in range(8)
]
decode_bound = max(
    sum(q8_bound[j] * abs(int(J[j, k])) for j in range(8))
    + abs(int(cc[0, k]))
    for k in range(8)
)
coefficient_bound = max(
    M,
    max(abs(int(v)) for v in D),
    max(abs(int(v)) for v in cc),
)
recurrence_bound = max(
    M * sum(abs(int(R[i, j])) for i in range(31)) + abs(int(b[j]))
    for j in range(31)
)
assert max(q8_bound + [decode_bound, coefficient_bound, recurrence_bound]) < 2**53

# Under the alternating-state invariant, the readout has at most one
# nonzero term. Reciprocal rounding plus one multiplication is < 3u.
readout_error_bound = 3 * (2.0 ** -53)
assert readout_error_bound < 1e-7

np.savez("/work/answer.npz", U=U, c=c, W=R, b=b, V=V, d=d)
print("Scale M:", M)
print("Exact affine identity: E @ D = M*I; offset @ D + cc = 0")
print("Maximum decoder absolute-sum bound:", decode_bound)
print("Maximum recurrent absolute-sum bound:", recurrence_bound)
print("Maximum integer coefficient magnitude:", coefficient_bound)
print("Analytic readout error bound:", readout_error_bound)
print("Saved /work/answer.npz; no network evaluations performed.")
