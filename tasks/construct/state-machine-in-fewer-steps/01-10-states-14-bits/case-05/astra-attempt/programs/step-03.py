# WHY: Construct weights from the stated gated-transition mechanism and certify
# a uniform floating-point error bound using constants and matrix residuals only.
import numpy as np
from fractions import Fraction

with np.load("/work/_public.npz") as f:
    T0 = f["transition_zero"]
    T1 = f["transition_one"]
    initial = f["initial"]
    accept = f["accept"]
    E = f["encoding"]
    offset = f["offset"]

S, L, H = 10, 14, 34

# Desired preactivation as a function of the unencoded input:
# A-block: initial@T0 - x[0]
# B-block: initial@T1 + x[0] - 1
# queue:   x[1], ..., x[13], 0
A = np.zeros((L, H), dtype=np.float64)
a = np.zeros(H, dtype=np.float64)
A[0, :S] = -1.0
A[0, S:2*S] = 1.0
a[:S] = initial @ T0
a[S:2*S] = initial @ T1 - 1.0
for j in range(L - 1):
    A[j + 1, 2*S + j] = 1.0

U = np.linalg.solve(E, A).astype(np.float64)
ld = np.longdouble
c = np.asarray(a.astype(ld) - offset.astype(ld) @ U.astype(ld),
               dtype=np.float64)

# Row-vector recurrence: destination-first transition, then branch gating.
R = np.zeros((H, H), dtype=np.float64)
b = np.zeros(H, dtype=np.float64)
R[:S, :S] = T0
R[S:2*S, :S] = T0
R[:S, S:2*S] = T1
R[S:2*S, S:2*S] = T1
R[2*S, :S] = -1.0
R[2*S, S:2*S] = 1.0
b[S:2*S] = -1.0
for j in range(L - 1):
    R[2*S + j + 1, 2*S + j] = 1.0

V = np.zeros((H, 1), dtype=np.float64)
V[:S, 0] = accept
V[S:2*S, 0] = accept
d = np.zeros(1, dtype=np.float64)

np.savez("/work/answer.npz", U=U, c=c, W=R, b=b, V=V, d=d)

# Exact rational residuals of stored float64 coefficients:
# x@(E@U-A) + (offset@U+c-a).
# Triangle bounds below hold for every x in [0,1]^14.
F = lambda z: Fraction.from_float(float(z))
Ef = [[F(z) for z in row] for row in E]
Uf = [[F(z) for z in row] for row in U]
of = [F(z) for z in offset]
residual_bound = np.zeros(H, dtype=np.float64)
max_matrix_residual = Fraction(0)
max_constant_residual = Fraction(0)
for j in range(H):
    r = sum((of[k] * Uf[k][j] for k in range(L)), Fraction(0))
    r += F(c[j]) - F(a[j])
    max_constant_residual = max(max_constant_residual, abs(r))
    total = abs(r)
    for i in range(L):
        rij = sum((Ef[i][k] * Uf[k][j] for k in range(L)), Fraction(0))
        rij -= F(A[i, j])
        max_matrix_residual = max(max_matrix_residual, abs(rij))
        total += abs(rij)
    residual_bound[j] = np.nextafter(float(total), np.inf)

# Standard gamma_n roundoff bounds for float64 dot products and bias adds.
u = ld(2) ** -53
def gamma(n):
    return ld(n) * u / (1 - ld(n) * u)

absU = np.abs(U.astype(ld))
q_abs_bound = np.sum(np.abs(E.astype(ld)), axis=0) + np.abs(offset.astype(ld))
q_roundoff = gamma(L + 1) * q_abs_bound
init_roundoff = (
    q_roundoff @ absU
    + gamma(L + 1) *
      ((q_abs_bound + q_roundoff) @ absU + np.abs(c.astype(ld)))
)
# Factor two is a conservative cushion for rounding in bound computations.
init_error = 2 * (residual_bound.astype(ld) + init_roundoff)
state_error = np.sum(init_error[:2*S])
queue_error = np.max(init_error[2*S:])
initial_state_error = state_error

# Ideal state blocks jointly contain a single one; the ideal queue is binary.
# State-to-state linear map has absolute row sum 2.
# Queue head contributes at most queue_error to each of 20 state units.
# A recurrent state preactivation's absolute summands sum to at most
# 3 + state_error + queue_error. Queue operations are exact copies/zeros.
for step in range(L - 1):
    arithmetic_error = 2 * (2*S) * gamma(H + 1) * (
        3 + state_error + queue_error
    )
    state_error = (
        2 * state_error + (2*S) * queue_error + arithmetic_error
    ) * (1 + ld("1e-12"))

output_error_bound = state_error + 2 * gamma(H + 1) * (1 + state_error)

print("Saved /work/answer.npz")
print("Parameters:", sum(z.size for z in (U, c, R, b, V, d)))
print("Max exact coefficient residual:", float(max_matrix_residual))
print("Max exact constant residual:", float(max_constant_residual))
print("Initial state L1 error bound:", float(initial_state_error))
print("Queue coordinate error bound:", float(queue_error))
print("Uniform final output error bound:", float(output_error_bound))
assert output_error_bound < ld("1e-7")

with open("/work/construction_certificate.txt", "w") as f:
    f.write(
        "Analytic gated-transition construction; no network evaluations.\n"
        f"Coefficient residual: {float(max_matrix_residual):.17g}\n"
        f"Constant residual: {float(max_constant_residual):.17g}\n"
        f"Uniform float64 output error bound: {float(output_error_bound):.17g}\n"
        "At time t, A+B is the state after t symbols; A is active for bit 0,\n"
        "B for bit 1. The 14 queue units hold the unread suffix padded by zeros.\n"
    )
