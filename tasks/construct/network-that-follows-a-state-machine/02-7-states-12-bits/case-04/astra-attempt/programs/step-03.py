# WHY: Compile the supplied program algebraically and certify float64 exactness over the entire Boolean cube; no network is run.
import os, json
import numpy as np
import sympy as sp

E = np.asarray(W["encoding"], dtype=np.float64)
offset = np.asarray(W["offset"], dtype=np.float64)
T0 = np.asarray(W["transition_zero"], dtype=np.float64)
T1 = np.asarray(W["transition_one"], dtype=np.float64)
initial = np.asarray(W["initial"], dtype=np.float64)
accept = np.asarray(W["accept"], dtype=np.float64)

for T in (T0, T1):
    assert np.all((T == 0) | (T == 1))
    assert np.all(T.sum(axis=1) == 1)
assert np.all((initial == 0) | (initial == 1)) and initial.sum() == 1
assert np.all((accept == 0) | (accept == 1))

# E = A/8. Choose integer C with A C = K I, K > 0.
A = np.rint(8 * E).astype(np.int64)
o8 = np.rint(8 * offset).astype(np.int64)
assert np.array_equal(8 * E, A)
assert np.array_equal(8 * offset, o8)
As = sp.Matrix(A.tolist())
detA = int(As.det())
assert detA != 0
K = abs(detA)
Cs = (1 if detA > 0 else -1) * As.adjugate()
assert As * Cs == K * sp.eye(12)
C = np.array([[int(v) for v in row] for row in Cs.tolist()], dtype=object)
decode_U = 8 * C
decode_c = -np.asarray(o8, dtype=object) @ C

# Bounds on |8q_j| for every Boolean input, without evaluating any input.
qlo = o8 + np.minimum(A, 0).sum(axis=0)
qhi = o8 + np.maximum(A, 0).sum(axis=0)
qabs = np.maximum(np.abs(qlo), np.abs(qhi)).astype(object)
decode_dot_bound = qabs @ np.abs(C)
decode_sum_bound = decode_dot_bound + np.abs(decode_c)
encoding_numerator_bound = int(
    np.max(np.abs(o8) + np.abs(A).sum(axis=0))
)

# Hidden layout: delay[0:24], state[24:31], zero_gate[31:38],
# one_gate[38:45]. Delay initially holds K*x0,0,K*x1,0,...,K*x11,0.
U = np.zeros((12, 45), dtype=np.float64)
c = np.zeros(45, dtype=np.float64)
R = np.zeros((45, 45), dtype=np.float64)
b = np.zeros(45, dtype=np.float64)
V = np.zeros((45, 1), dtype=np.float64)
d = np.zeros(1, dtype=np.float64)

bit_slots = 2 * np.arange(12)
U[:, bit_slots] = np.asarray(decode_U, dtype=np.float64)
c[bit_slots] = np.asarray(decode_c, dtype=np.float64)
c[24:31] = K * initial

# Shift delay line one position per recurrent step.
R[np.arange(1, 24), np.arange(23)] = 1.0

# z_i = ReLU(s_i - bit); o_i = ReLU(s_i + bit - K).
for i in range(7):
    R[24 + i, 31 + i] = 1.0
    R[0, 31 + i] = -1.0
    R[24 + i, 38 + i] = 1.0
    R[0, 38 + i] = 1.0
b[38:45] = -float(K)

# s_next = z T0 + o T1.
R[31:38, 24:31] = T0
R[38:45, 24:31] = T1
V[24:31, 0] = accept / float(K)

# All decoding products/sums are integers. All recurrent values are 0 or K.
# Bound absolute partial sums, including bias, below float64's exact-integer limit.
recurrence_bound = int(np.max(
    np.abs(R).sum(axis=0).astype(np.int64) * K
    + np.abs(b).astype(np.int64)
))
safety_bound = max(
    encoding_numerator_bound,
    int(np.max(np.abs(decode_U))),
    int(np.max(decode_sum_bound)),
    recurrence_bound,
    K
)
assert safety_bound < 2**53
assert np.array_equal(
    np.asarray(decode_U, dtype=np.float64).astype(object), decode_U
)
assert np.array_equal(
    np.asarray(decode_c, dtype=np.float64).astype(object), decode_c
)

# Only the final reciprocal/product can round: at most 3 unit roundoffs.
output_error_bound = 3 * (2.0 ** -53)
assert output_error_bound < 1e-7

os.makedirs("/work", exist_ok=True)
np.savez("/work/answer.npz", U=U, c=c, W=R, b=b, V=V, d=d)
report = {
    "scale_K": K,
    "encoding_determinant_integer_matrix": detA,
    "max_exact_integer_bound": safety_bound,
    "float64_exact_integer_limit": 2**53,
    "uniform_output_error_bound": output_error_bound,
    "network_executions": 0
}
with open("/work/construction_report.json", "w") as f:
    json.dump(report, f, indent=2)
print(json.dumps(report, indent=2))
print("Saved /work/answer.npz")
