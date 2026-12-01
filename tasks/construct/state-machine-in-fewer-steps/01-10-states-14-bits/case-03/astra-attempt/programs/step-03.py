# WHY: Construct weights algebraically and certify a whole-domain roundoff bound; no input-specific network evaluation is performed.
import json
import numpy as np
import sympy as sp

T0 = np.array(W["transition_zero"], dtype=np.float64)
T1 = np.array(W["transition_one"], dtype=np.float64)
initial = np.array(W["initial"], dtype=np.float64)
accept = np.array(W["accept"], dtype=np.float64)
E = np.array(W["encoding"], dtype=np.float64)
offset = np.array(W["offset"], dtype=np.float64)
n, L = T0.shape[0], E.shape[0]
H = 2*n + L
assert (n, L, H) == (10, 14, 34)
for T in (T0, T1):
    assert np.all((T == 0) | (T == 1))
    assert np.all(T.sum(axis=1) == 1)
assert np.all((initial == 0) | (initial == 1)) and initial.sum() == 1
assert np.all((accept == 0) | (accept == 1))

def exact_matrix(a):
    a = np.asarray(a)
    return sp.Matrix([[sp.Rational(float(v)) for v in row] for row in a])

# Desired initialization preactivation: x @ A + p.
# State blocks: ReLU(initial*T0 - x[0]), ReLU(initial*T1 + x[0] - 1).
# Register: x[0], ..., x[13].
A = np.zeros((L, H), dtype=np.float64)
A[0, :n] = -1
A[0, n:2*n] = 1
A[:, 2*n:] = np.eye(L)
p = np.zeros(H, dtype=np.float64)
p[:n] = initial @ T0
p[n:2*n] = initial @ T1 - 1

Ee = exact_matrix(E)
oe = exact_matrix(offset[None, :])
Ae = exact_matrix(A)
pe = exact_matrix(p[None, :])
U_ideal = Ee.inv() * Ae
U = np.array(U_ideal.tolist(), dtype=np.float64)
Ue = exact_matrix(U)
# Cancel the offset using the actual rounded U.
c_ideal = pe - oe*Ue
c = np.array(c_ideal.tolist(), dtype=np.float64).reshape(H)

R = np.zeros((H, H), dtype=np.float64)
R[:n, :n] = T0
R[n:2*n, :n] = T0
R[:n, n:2*n] = T1
R[n:2*n, n:2*n] = T1
R[2*n + 1, :n] = -1
R[2*n + 1, n:2*n] = 1
for j in range(1, L):
    R[2*n + j, 2*n + j - 1] = 1
b = np.zeros(H, dtype=np.float64)
b[n:2*n] = -1

V = np.zeros((H, 1), dtype=np.float64)
V[:n, 0] = accept
V[n:2*n, 0] = accept
d = np.zeros(1, dtype=np.float64)

tensors = dict(U=U, c=c, W=R, b=b, V=V, d=d)
assert all(a.dtype == np.float64 and np.all(np.isfinite(a))
           for a in tensors.values())
assert sum(a.size for a in tensors.values()) == 1735
np.savez("/work/answer.npz", **tensors)

# Exact rational residuals of the stored affine initialization.
ce = exact_matrix(c[None, :])
linear_residual = Ee*Ue - Ae
constant_residual = oe*Ue + ce - pe
affine_error = [
    sum(abs(linear_residual[i, j]) for i in range(L))
    + abs(constant_residual[0, j])
    for j in range(H)
]

# IEEE float64 standard dot-product bounds, uniformly over x in {0,1}^14.
u = sp.Rational(1, 2**53)
def gamma(k):
    return k*u / (1-k*u)

q_magnitude = [
    sum(abs(Ee[i, j]) for i in range(L)) + abs(oe[0, j])
    for j in range(L)
]
q_roundoff = [gamma(L+1)*v for v in q_magnitude]
init_error = []
for j in range(H):
    propagated_q_error = sum(q_roundoff[i]*abs(Ue[i, j]) for i in range(L))
    affine_roundoff = gamma(L+1) * (
        sum((q_magnitude[i]+q_roundoff[i])*abs(Ue[i, j]) for i in range(L))
        + abs(ce[0, j])
    )
    init_error.append(affine_error[j] + propagated_q_error + affine_roundoff)

state_error_initial = sum(init_error[:2*n])
register_error = max(init_error[2*n:])
state_error = state_error_initial

# Each transition matrix has row sum 1. Thus the two state blocks together
# amplify L1 state error by at most 2, plus 2*n times the bit error.
# Register shifts are exact copies, so their error never increases.
# Total absolute affine summands in the state block are at most
# 2*(1+state_error) + 2*n*(1+register_error) + n.
g = gamma(H+1)
for _ in range(L-1):
    state_error = (
        2*state_error + 2*n*register_error
        + g*(2*(1+state_error) + 2*n*(1+register_error) + n)
    )
output_error = state_error + g*(1+state_error)
assert output_error < sp.Rational(1, 10**7)

def upward_float(v):
    return float(np.nextafter(float(v), np.inf))

certificate = {
    "analysis": "Construction and whole-domain roundoff bound; no forward runs",
    "max_affine_residual_bound": upward_float(max(affine_error)),
    "initial_state_L1_error_bound": upward_float(state_error_initial),
    "register_Linf_error_bound": upward_float(register_error),
    "final_output_absolute_error_bound": upward_float(output_error),
    "parameters": sum(a.size for a in tensors.values()),
}
with open("/work/construction_certificate.json", "w") as f:
    json.dump(certificate, f, indent=2)
print(json.dumps(certificate, indent=2))
print("Wrote /work/answer.npz")
