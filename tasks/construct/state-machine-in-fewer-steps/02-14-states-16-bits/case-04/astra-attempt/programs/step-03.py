# WHY: BUILD_AND_BOUND analytically compiles the supplied automaton and bounds
# all-domain numerical error using weights only; it evaluates no network inputs.
import numpy as np
from fractions import Fraction as F
from pathlib import Path

p = np.load("/work/_public.npz", allow_pickle=False)
T0, T1 = p["transition_zero"], p["transition_one"]
initial, accept = p["initial"], p["accept"]
encoding, offset = p["encoding"], p["offset"]
n, L = len(initial), len(offset)
H = 2*n + L
assert (n, L, H) == (14, 16, 44)
for T in (T0, T1):
    assert np.all((T == 0) | (T == 1))
    assert np.all(T.sum(axis=1) == 1)
assert np.all((initial == 0) | (initial == 1)) and initial.sum() == 1
assert np.all((accept == 0) | (accept == 1))

# Desired affine initialization in unencoded coordinates.
D = np.zeros((L, H), dtype=np.float64)
a = np.zeros(H, dtype=np.float64)
D[0, :n] = -1
D[0, n:2*n] = 1
D[:, 2*n:] = np.eye(L)
a[:n] = initial @ T0                 # weight-by-weight product
a[n:2*n] = initial @ T1 - 1
U = np.linalg.solve(encoding, D)
c = a - offset @ U

W = np.zeros((H, H), dtype=np.float64)
b = np.zeros(H, dtype=np.float64)
W[:n, :n] = T0
W[n:2*n, :n] = T0
W[:n, n:2*n] = T1
W[n:2*n, n:2*n] = T1
W[2*n+1, :n] = -1                  # r_2 is the next unread symbol
W[2*n+1, n:2*n] = 1
b[n:2*n] = -1
for j in range(L-1):
    W[2*n+j+1, 2*n+j] = 1          # shift left, append zero

V = np.zeros((H, 1), dtype=np.float64)
V[:n, 0] = accept
V[n:2*n, 0] = accept
d = np.zeros(1, dtype=np.float64)
tensors = dict(U=U, c=c, W=W, b=b, V=V, d=d)
assert all(x.dtype == np.float64 and np.all(np.isfinite(x))
           for x in tensors.values())
assert sum(x.size for x in tensors.values()) == 2773

# Certify that q=x@encoding+offset is exactly representable and computed
# exactly for every Boolean x: all partial sums are small multiples of 1/16.
assert np.all(encoding*16 == np.rint(encoding*16))
assert np.all(offset*16 == np.rint(offset*16))
assert np.max(np.abs(encoding*16).sum(axis=0) + np.abs(offset*16)) < 2**53

def frac(x):
    return F.from_float(float(x))
EF = [[frac(x) for x in row] for row in encoding]
UF = [[frac(x) for x in row] for row in U]
OF = [frac(x) for x in offset]
CF = [frac(x) for x in c]

# Exact coordinatewise upper bounds on |q| over the complete cube.
qmax = []
for j in range(L):
    lo = OF[j] + sum((min(EF[i][j], F(0)) for i in range(L)), F(0))
    hi = OF[j] + sum((max(EF[i][j], F(0)) for i in range(L)), F(0))
    qmax.append(max(abs(lo), abs(hi)))

def gamma(k):
    return F(k, 2**53-k)

# Exact rational residuals of stored float64 coefficients.
initial_error = []
coefficient_residuals = []
for j in range(H):
    coefficient_error = sum(
        (abs(sum((EF[i][k]*UF[k][j] for k in range(L)), F(0))
             - frac(D[i, j])) for i in range(L)), F(0))
    offset_error = abs(
        sum((OF[k]*UF[k][j] for k in range(L)), F(0))
        + CF[j] - frac(a[j]))
    residual = coefficient_error + offset_error
    magnitude = sum((qmax[k]*abs(UF[k][j]) for k in range(L)), F(0)) + abs(CF[j])
    # ReLU is 1-Lipschitz, so the preactivation bound also bounds h.
    initial_error.append(residual + gamma(L+1)*magnitude)
    coefficient_residuals.append(residual)

state_error = sum(initial_error[:2*n], F(0))
register_error = max(initial_error[2*n:])
initial_state_error = state_error
g = gamma(H+1)

# This propagates scalar error bounds, not network activations.
# State rows have total absolute outgoing weight 2; the selected register
# coordinate feeds 2*n gates. Register copies introduce no additional error.
for step in range(L-1):
    roundoff = g * (2*(1+state_error)
                   + 2*n*(1+register_error) + n)
    state_error = 2*state_error + 2*n*register_error + roundoff
output_error_bound = state_error + g*(1+state_error)
assert output_error_bound < F(1, 10_000_000)

np.savez("/work/answer.npz", **tensors)

def upward_float(x):
    return float(np.nextafter(float(x), np.inf))
report = {
    "encoding_condition": float(np.linalg.cond(encoding)),
    "max_initial_affine_residual_bound": upward_float(max(coefficient_residuals)),
    "initial_state_L1_error_bound": upward_float(initial_state_error),
    "register_coordinate_error_bound": upward_float(register_error),
    "all_domain_output_error_bound": upward_float(output_error_bound),
    "parameter_count": sum(x.size for x in tensors.values()),
    "network_evaluations": 0,
}
print(report)
Path("/work/certificate.txt").write_text(
    repr(report) + "\nExact output-error bound:\n" + str(output_error_bound) + "\n")
print("Saved /work/answer.npz")
