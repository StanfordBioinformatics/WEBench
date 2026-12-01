# WHY: Compile the automaton analytically and certify a uniform float64 error bound
# using coefficient identities and error inequalities, not network evaluations.
import numpy as np
from fractions import Fraction as F
import json

T0 = np.asarray(W["transition_zero"], dtype=np.float64)
T1 = np.asarray(W["transition_one"], dtype=np.float64)
s0 = np.asarray(W["initial"], dtype=np.float64)
accept = np.asarray(W["accept"], dtype=np.float64)
E = np.asarray(W["encoding"], dtype=np.float64)
offset = np.asarray(W["offset"], dtype=np.float64)

n, L = len(s0), E.shape[0]
H = 2*n + L
assert (n, L, H) == (10, 14, 34)
for T in (T0, T1):
    assert np.all((T == 0) | (T == 1))
    assert np.all(T.sum(axis=1) == 1)
assert np.all((s0 == 0) | (s0 == 1)) and s0.sum() == 1
assert np.all((accept == 0) | (accept == 1))

# Desired initialization before ReLU, expressed directly in the original bits:
# zero block: s0 - x[0]; one block: s0 + x[0] - 1; register: x.
A = np.zeros((L, H), dtype=np.float64)
A[0, :n] = -1.0
A[0, n:2*n] = 1.0
A[:, 2*n:] = np.eye(L, dtype=np.float64)
a = np.concatenate((s0, s0 - 1.0, np.zeros(L)))

# Undo the supplied affine encoding algebraically.
U = np.linalg.solve(E, A)
c = a - offset @ U

# For split blocks z,o, p=z@T0+o@T1 is the updated one-hot state.
# Gate p using register[1], then shift the register left.
R = np.zeros((H, H), dtype=np.float64)
R[:n, :n] = T0
R[n:2*n, :n] = T1
R[:n, n:2*n] = T0
R[n:2*n, n:2*n] = T1
R[2*n+1, :n] = -1.0
R[2*n+1, n:2*n] = 1.0
for j in range(L-1):
    R[2*n+j+1, 2*n+j] = 1.0
b = np.zeros(H, dtype=np.float64)
b[n:2*n] = -1.0

# The last pending transition is absorbed into the linear readout.
V = np.zeros((H, 1), dtype=np.float64)
V[:n, 0] = T0 @ accept
V[n:2*n, 0] = T1 @ accept
d = np.zeros(1, dtype=np.float64)

params = {"U": U, "c": c, "W": R, "b": b, "V": V, "d": d}
assert all(p.dtype == np.float64 and np.isfinite(p).all() for p in params.values())
np.savez("/work/answer.npz", **params)

# Exact rational arithmetic below certifies the saved float64 coefficients.
# All quantities are domain-wide error radii or coefficient expressions.
def fv(v):
    return [F(float(x)) for x in v]
def fm(M):
    return [fv(row) for row in M]

EF, UF, AF = fm(E), fm(U), fm(A)
of, cf, af = fv(offset), fv(c), fv(a)
unit_roundoff = F(1, 2**53)
def gamma(k):
    return k * unit_roundoff / (1 - k * unit_roundoff)
g_init = gamma(L + 2)
g_rec = gamma(H + 2)

# Exact mismatch of the composed affine initializer, bounded over [0,1]^L.
residual = []
for j in range(H):
    linear = sum(
        abs(sum(EF[i][k] * UF[k][j] for k in range(L)) - AF[i][j])
        for i in range(L)
    )
    constant = abs(sum(of[k] * UF[k][j] for k in range(L)) + cf[j] - af[j])
    residual.append(linear + constant)

# Bounds for encoding and initialization arithmetic, uniform on the cube.
qmag = [sum(abs(EF[i][k]) for i in range(L)) + abs(of[k]) for k in range(L)]
qerr = [g_init * x for x in qmag]
radii = []
for j in range(H):
    inherited = sum(qerr[k] * abs(UF[k][j]) for k in range(L))
    arithmetic = g_init * (
        sum((qmag[k] + qerr[k]) * abs(UF[k][j]) for k in range(L)) + abs(cf[j])
    )
    radii.append(residual[j] + inherited + arithmetic)
initial_max_radius = max(radii)

# In exact arithmetic every hidden coordinate lies in [0,1].
# ReLU is 1-Lipschitz. Propagate only error bounds through 13 tied steps.
columns = [
    [(i, F(float(abs(R[i, j])))) for i in range(H) if R[i, j] != 0]
    for j in range(H)
]
bf = fv(b)
for _ in range(L-1):
    new_radii = []
    for j, entries in enumerate(columns):
        propagated = sum((radii[i] * w for i, w in entries), F(0))
        magnitude = sum(((1 + radii[i]) * w for i, w in entries), F(0)) + abs(bf[j])
        new_radii.append(propagated + g_rec * magnitude)
    radii = new_radii

vf = fv(V[:, 0])
output_radius = sum(radii[i] * abs(vf[i]) for i in range(H))
output_radius += g_rec * (
    sum((1 + radii[i]) * abs(vf[i]) for i in range(H)) + abs(F(float(d[0])))
)
assert output_radius < F(1, 10**7)

report = {
    "max_exact_affine_residual_bound": float(max(residual)),
    "max_initial_coordinate_error_bound": float(initial_max_radius),
    "uniform_output_error_bound": float(output_radius),
    "parameter_count": sum(p.size for p in params.values()),
    "network_evaluations": 0,
    "arithmetic_assumption": "standard float64 dot-product rounding bounds",
}
with open("/work/compiler_certificate.json", "w") as f:
    json.dump(report, f, indent=2)
print(json.dumps(report, indent=2))
print("Saved /work/answer.npz:", {k: v.shape for k, v in params.items()})
