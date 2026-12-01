# WHY: Compile the supplied automaton analytically and bound float64 error over
# the entire Boolean cube. This does not evaluate any input or hidden activation.
import numpy as np
from fractions import Fraction
from pathlib import Path

data = W
T0 = np.asarray(data["transition_zero"], dtype=np.float64)
T1 = np.asarray(data["transition_one"], dtype=np.float64)
initial = np.asarray(data["initial"], dtype=np.float64)
accept = np.asarray(data["accept"], dtype=np.float64)
encoding = np.asarray(data["encoding"], dtype=np.float64)
offset = np.asarray(data["offset"], dtype=np.float64)

S, L = len(initial), len(offset)
H = 2*S + L
assert (S, L, H) == (14, 16, 44)
for T in (T0, T1):
    assert T.shape == (S, S)
    assert np.all((T == 0) | (T == 1))
    assert np.all(T.sum(axis=1) == 1)
assert np.all((initial == 0) | (initial == 1)) and initial.sum() == 1
assert np.all((accept == 0) | (accept == 1))
assert encoding.shape == (L, L)
i0 = int(np.flatnonzero(initial)[0])

# Desired initialization before ReLU, expressed in unencoded coordinates.
# Only initial-state units are used: ReLU(1-2*x1), ReLU(2*x1-1).
# The final L coordinates hold the input-bit shift register.
A = np.zeros((L, H), dtype=np.float64)
t = np.zeros(H, dtype=np.float64)
A[0, i0] = -2.0
A[0, S+i0] = 2.0
t[i0] = 1.0
t[S+i0] = -1.0
A[:, 2*S:] = np.eye(L)
U = np.linalg.solve(encoding, A)

F = lambda z: Fraction.from_float(float(z))
zero = Fraction(0)
Ef = [[F(z) for z in row] for row in encoding]
of = [F(z) for z in offset]
Uf = [[F(z) for z in row] for row in U]
Af = [[F(z) for z in row] for row in A]
tf = [F(z) for z in t]

# Compensate the supplied offset using exact rational arithmetic before rounding.
c = np.array([
    float(tf[j] - sum((of[k]*Uf[k][j] for k in range(L)), zero))
    for j in range(H)
], dtype=np.float64)

R = np.zeros((H, H), dtype=np.float64)
b = np.zeros(H, dtype=np.float64)

# p = a @ T0 + b_state @ T1.
# a_next = ReLU(p - 2*next_bit)
# b_next = ReLU(p + 2*next_bit - 2)
R[:S, :S] = T0
R[S:2*S, :S] = T1
R[:S, S:2*S] = T0
R[S:2*S, S:2*S] = T1
R[2*S+1, :S] = -2.0
R[2*S+1, S:2*S] = 2.0
b[S:2*S] = -2.0

# The second register slot supplies the next bit; shift left each step.
for j in range(1, L):
    R[2*S+j, 2*S+j-1] = 1.0

V = np.zeros((H, 1), dtype=np.float64)
V[:S, 0] = T0 @ accept
V[S:2*S, 0] = T1 @ accept
d = np.zeros(1, dtype=np.float64)

# Certificate: exact coefficient residuals and conservative roundoff bounds.
# gamma_n is the standard bound for a float64 dot product plus bias.
u = Fraction(1, 2**53)
gamma = lambda n: n*u / (1-n*u)
g17, g45 = gamma(17), gamma(45)
# Also cover possible subnormal rounding with generous absolute allowances.
tiny = Fraction(1, 2**1074)
qmag = [
    abs(of[j]) + sum((abs(Ef[i][j]) for i in range(L)), zero)
    for j in range(L)
]
qerr = [g17*m + 64*tiny for m in qmag]
cf = [F(z) for z in c]
init_bounds = []
for j in range(H):
    residual = abs(
        sum((of[k]*Uf[k][j] for k in range(L)), zero) + cf[j] - tf[j]
    )
    for i in range(L):
        residual += abs(
            sum((Ef[i][k]*Uf[k][j] for k in range(L)), zero) - Af[i][j]
        )
    propagated = sum((qerr[k]*abs(Uf[k][j]) for k in range(L)), zero)
    magnitude = abs(cf[j]) + sum(
        ((qmag[k]+qerr[k])*abs(Uf[k][j]) for k in range(L)), zero
    )
    init_bounds.append(residual + propagated + g17*magnitude + 64*tiny)

unused = [j for j in range(2*S) if j not in (i0, S+i0)]
assert np.all(U[:, unused] == 0) and np.all(c[unused] == 0)
state_error = max(init_bounds[i0], init_bounds[S+i0])
bit_error = max(init_bounds[2*S:])
assert state_error < Fraction(1, 2)
assert bit_error < Fraction(1, 4)
initial_state_error = state_error
minimum_off_margin = Fraction(1)

# Register copying is exact. Deterministic transition rows contract L1 error.
# The unused block remains zero; only S selected coordinates accumulate error.
for step in range(L-1):
    rounding = g45*(5 + state_error + 2*bit_error) + 128*tiny
    off_margin = 1 - state_error - 2*bit_error - rounding
    assert off_margin > 0
    minimum_off_margin = min(minimum_off_margin, off_margin)
    state_error += 2*S*bit_error + S*rounding

output_bound = state_error + g45*(1+state_error) + 128*tiny
assert output_bound < F(1e-7)

tensors = dict(U=U, c=c, W=R, b=b, V=V, d=d)
assert sum(a.size for a in tensors.values()) == 2773
assert all(a.dtype == np.float64 and np.isfinite(a).all()
           for a in tensors.values())
np.savez("/work/answer.npz", **tensors)

upper_float = lambda z: np.nextafter(float(z), np.inf)
report = (
    f"Encoding condition number: {np.linalg.cond(encoding):.8g}\n"
    f"Initial state index (zero-based): {i0}\n"
    f"Initial state L1 error bound: {upper_float(initial_state_error):.12g}\n"
    f"Register error bound: {upper_float(bit_error):.12g}\n"
    f"Unused-block margin lower bound: "
    f"{np.nextafter(float(minimum_off_margin), -np.inf):.12g}\n"
    f"All-input absolute output error bound: {upper_float(output_bound):.12g}\n"
    f"Saved /work/answer.npz with {sum(a.size for a in tensors.values())} parameters.\n"
    "No network evaluations were performed.\n"
)
Path("/work/certificate.txt").write_text(report)
print(report)
