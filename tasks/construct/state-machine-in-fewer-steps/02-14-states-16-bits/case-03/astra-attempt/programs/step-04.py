# WHY: Compile the finite-state program algebraically and certify an all-domain
# floating-point error bound using weights only; no network is evaluated.
import numpy as np
from fractions import Fraction

T0 = np.array(W["transition_zero"], dtype=np.float64)
T1 = np.array(W["transition_one"], dtype=np.float64)
s0 = np.array(W["initial"], dtype=np.float64)
accept = np.array(W["accept"], dtype=np.float64)
E = np.array(W["encoding"], dtype=np.float64)
o = np.array(W["offset"], dtype=np.float64)

S, L = len(s0), len(o)
H = 2*S + L
assert (S, L, H) == (14, 16, 44)

# Desired initialization before ReLU: [(1-x1)*s0, x1*s0, x].
A = np.zeros((L, H), dtype=np.float64)
C = np.zeros(H, dtype=np.float64)
A[0, :S] = -s0
A[0, S:2*S] = s0
A[:, 2*S:] = np.eye(L, dtype=np.float64)
C[:S] = s0
U = np.linalg.solve(E, A)
c = C - o @ U

# Hidden layout: a[14], b[14], z[16].
# After processing bit k, z = (x_k, x_{k+1}, ..., x_16, 0, ...).
RW = np.zeros((H, H), dtype=np.float64)
b = np.zeros(H, dtype=np.float64)
transitions = np.vstack((T0, T1))
RW[:2*S, :S] = transitions
RW[:2*S, S:2*S] = transitions
next_bit_unit = 2*S + 1
RW[next_bit_unit, :S] = -2.0
RW[next_bit_unit, S:2*S] = 2.0
b[S:2*S] = -2.0
for j in range(L-1):
    RW[2*S+j+1, 2*S+j] = 1.0

# Apply the final deferred transition in the readout.
V = np.zeros((H, 1), dtype=np.float64)
V[:S, 0] = T0 @ accept
V[S:2*S, 0] = T1 @ accept
d = np.zeros(1, dtype=np.float64)

tensors = dict(U=U, c=c, W=RW, b=b, V=V, d=d)
for name, arr in tensors.items():
    assert arr.dtype == np.float64 and np.isfinite(arr).all()
np.savez("/work/answer.npz", **tensors)

# Exact rational residuals for the stored initialization coefficients.
# These are coefficient calculations, not input/activation calculations.
F = lambda v: Fraction.from_float(float(v))
Er = [[F(v) for v in row] for row in E]
Ur = [[F(v) for v in row] for row in U]
orr = [F(v) for v in o]
cr = [F(v) for v in c]
max_linear_sum = Fraction(0)
max_bias_residual = Fraction(0)
max_affine_bound = Fraction(0)
for j in range(H):
    linear_sum = sum(
        abs(sum(Er[i][k]*Ur[k][j] for k in range(L)) - F(A[i,j]))
        for i in range(L)
    )
    bias_residual = abs(
        sum(orr[k]*Ur[k][j] for k in range(L)) + cr[j] - F(C[j])
    )
    max_linear_sum = max(max_linear_sum, linear_sum)
    max_bias_residual = max(max_bias_residual, bias_residual)
    max_affine_bound = max(max_affine_bound, linear_sum + bias_residual)

def upper_float(v):
    return float(np.nextafter(float(v), np.inf))

q_abs_bound = upper_float(max(
    sum(abs(Er[i][j]) for i in range(L)) + abs(orr[j])
    for j in range(L)
))
u_column_norm = upper_float(max(
    sum(abs(Ur[i][j]) for i in range(L)) for j in range(H)
))
c_abs_bound = upper_float(max(abs(v) for v in cr))
affine_bound = upper_float(max_affine_bound)

# eps is twice unit roundoff, deliberately conservative.
eps = np.finfo(np.float64).eps
def gamma(k):
    return k*eps / (1.0-k*eps)

q_error = gamma(L+1)*q_abs_bound
initial_error = 2.0 * (
    affine_bound
    + q_error*u_column_norm
    + gamma(L+1)*((q_abs_bound+q_error)*u_column_norm+c_abs_bound)
)

# Shift-register copies are exact. Let delta bound each decoded bit's error.
# Row-stochastic transitions cannot increase state-pair L1 error.
# Only one gate branch survives, so each step adds at most
# S*(2*delta + gate_arithmetic_error).
gate_arithmetic_error = 6.0*gamma(H+1)
state_error_bound = (
    2*S*initial_error
    + (L-1)*S*(2.0*initial_error+gate_arithmetic_error)
)
assert state_error_bound + 2*initial_error + gate_arithmetic_error < 0.5
output_error_bound = state_error_bound + 2.0*gamma(H+1)
assert output_error_bound < 1e-7

print("Construction/certificate block:")
print("max column-sum coefficient residual:", upper_float(max_linear_sum))
print("max constant residual:", upper_float(max_bias_residual))
print("uniform initialization error bound:", initial_error)
print("all-domain final output error bound:", output_error_bound)
print("parameter count:", sum(a.size for a in tensors.values()))
print("Saved /work/answer.npz; no network evaluations performed.")
