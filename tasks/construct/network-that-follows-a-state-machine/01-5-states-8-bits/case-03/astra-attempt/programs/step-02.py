# WHY: Compile the supplied transitions directly into a two-phase ReLU circuit,
# and certify a uniform numerical-error bound using weights and domain invariants.
import numpy as np
import sympy as sp
from pathlib import Path

Path("/work").mkdir(exist_ok=True)
T0 = np.asarray(W["transition_zero"], dtype=np.float64)
T1 = np.asarray(W["transition_one"], dtype=np.float64)
initial = np.asarray(W["initial"], dtype=np.float64)
accept = np.asarray(W["accept"], dtype=np.float64)
E = np.asarray(W["encoding"], dtype=np.float64)
offset = np.asarray(W["offset"], dtype=np.float64)

for T in (T0, T1):
    assert np.all((T == 0) | (T == 1))
    assert np.all(T.sum(axis=1) == 1)
assert np.all((initial == 0) | (initial == 1)) and initial.sum() == 1
assert np.all((accept == 0) | (accept == 1))

def exact_matrix(a):
    a = np.asarray(a)
    return sp.Matrix(a.shape[0], a.shape[1],
                     lambda i, j: sp.Rational(float(a[i, j])))

Er = exact_matrix(E)
offset_r = exact_matrix(offset.reshape(1, -1))

U = np.zeros((8, 31), dtype=np.float64)
c = np.zeros(31, dtype=np.float64)
Wr = np.zeros((31, 31), dtype=np.float64)
b = np.zeros(31, dtype=np.float64)
V = np.zeros((31, 1), dtype=np.float64)
d = np.zeros(1, dtype=np.float64)

# Initialization: [x0,0,x1,0,...,x7,0], initial state, zero branches.
U[:, 0:16:2] = np.array(Er.inv().tolist(), dtype=np.float64)
Ur = exact_matrix(U)
bias_exact = -offset_r * Ur
for j in range(0, 16, 2):
    c[j] = float(bias_exact[0, j])
c[16:21] = initial

# Shift one register position per recurrence.
for j in range(15):
    Wr[j + 1, j] = 1.0

# Branches: z_i = ReLU(s_i - head), o_i = ReLU(s_i + head - 1).
for i in range(5):
    Wr[16 + i, 21 + i] = 1.0
    Wr[0, 21 + i] = -1.0
    Wr[16 + i, 26 + i] = 1.0
    Wr[0, 26 + i] = 1.0
b[26:31] = -1.0

# State: s_next = z @ T0 + o @ T1.
Wr[21:26, 16:21] = T0
Wr[26:31, 16:21] = T1
V[16:21, 0] = accept

np.savez("/work/answer.npz", U=U, c=c, W=Wr, b=b, V=V, d=d)

# Exact coefficient residual relative to ideal initialization.
P = np.zeros((8, 31), dtype=np.float64)
for i in range(8):
    P[i, 2*i] = 1.0
k = np.zeros(31, dtype=np.float64)
k[16:21] = initial
R = Er * Ur - exact_matrix(P)
r = offset_r * Ur + exact_matrix((c-k).reshape(1, -1))
algebraic_error = np.array([
    float(sum(abs(R[i, j]) for i in range(8)) + abs(r[0, j]))
    for j in range(31)
])

# Global error bounds, not activations for any particular input.
# The exact circuit invariant is that all hidden coordinates are Boolean:
# even times have a one-hot state and zero branches; odd times the reverse.
u = np.finfo(np.float64).eps / 2
def gamma(n):
    return n*u / (1-n*u)

absU = np.abs(U)
q_magnitude = np.abs(E).sum(axis=0) + np.abs(offset)
q_error = 2*gamma(9)*q_magnitude
init_roundoff = 2*gamma(9)*(
    (q_magnitude + q_error) @ absU + np.abs(c)
)
error = 2*(algebraic_error + q_error @ absU + init_roundoff)
initial_error_bound = float(error.max())

absW = np.abs(Wr)
for _ in range(16):
    affine_roundoff = 2*gamma(32)*(
        (np.ones(31) + error) @ absW + np.abs(b)
    )
    error = (error @ absW + affine_roundoff) * (1 + 1e-12)

output_roundoff = 2*gamma(32)*(
    (np.ones(31) + error) @ np.abs(V) + np.abs(d)
)
output_error_bound = float(
    ((error @ np.abs(V) + output_roundoff) * (1 + 1e-12))[0]
)
assert output_error_bound < 1e-7

print("Saved /work/answer.npz")
print("Parameter count:", sum(a.size for a in (U, c, Wr, b, V, d)))
print("Maximum exact affine coefficient-error bound:",
      float(algebraic_error.max()))
print("Uniform initialization error bound:", initial_error_bound)
print("Uniform final output error bound:", output_error_bound)
print("No network executions or behavioral fitting performed.")
