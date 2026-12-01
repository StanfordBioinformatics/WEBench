# WHY: Compile the supplied program directly into weights and bound numerical error over the entire Boolean cube, without evaluating any network inputs.
import json
from pathlib import Path
import numpy as np
import sympy as sp

E = np.array(W["encoding"], dtype=np.float64, copy=True)
offset = np.array(W["offset"], dtype=np.float64, copy=True)
T0 = np.array(W["transition_zero"], dtype=np.float64, copy=True)
T1 = np.array(W["transition_one"], dtype=np.float64, copy=True)
initial = np.array(W["initial"], dtype=np.float64, copy=True)
accept = np.array(W["accept"], dtype=np.float64, copy=True)

def rational_matrix(a):
    a = np.asarray(a)
    return sp.Matrix(a.shape[0], a.shape[1],
                     lambda i, j: sp.Rational(float(a[i, j])))

Er = rational_matrix(E)
Or = rational_matrix(offset.reshape(1, 16))
Dexact = Er.inv()
D = np.array(Dexact.tolist(), dtype=np.float64)
Dr = rational_matrix(D)
ca_exact = -(Or * Dr)
ca = np.array([float(ca_exact[0, j]) for j in range(16)], dtype=np.float64)
car = rational_matrix(ca.reshape(1, 16))

# All residual calculations use exact rationals representing the stored floats.
residual = Er * Dr - sp.eye(16)
constant_residual = Or * Dr + car
qabs = [sum(abs(Er[i, j]) for i in range(16)) + abs(Or[0, j])
        for j in range(16)]
gamma17 = sp.Rational(17, 2**53 - 17)
qerror = [gamma17 * v for v in qabs]
decode_bounds = []
algebraic_bounds = []
for j in range(16):
    algebraic = sum(abs(residual[i, j]) for i in range(16)) + abs(constant_residual[0, j])
    propagated = sum(qerror[k] * abs(Dr[k, j]) for k in range(16))
    initialization_roundoff = gamma17 * (
        sum((qabs[k] + qerror[k]) * abs(Dr[k, j]) for k in range(16))
        + abs(car[0, j])
    )
    algebraic_bounds.append(algebraic)
    decode_bounds.append(algebraic + propagated + initialization_roundoff)
delta = max(decode_bounds)

# Layout: state [0:20], zero gates [20:40], one gates [40:60],
# current tape [60:76], delayed tape [76:92].
guard = sp.Rational(1, 2**30)
eps = float(guard)
U = np.zeros((16, 92), dtype=np.float64)
c = np.zeros(92, dtype=np.float64)
R = np.zeros((92, 92), dtype=np.float64)
b = np.zeros(92, dtype=np.float64)
V = np.zeros((92, 1), dtype=np.float64)
d = np.zeros(1, dtype=np.float64)

U[:, 60:76] = D
c[60:76] = ca
c[:20] = float(1 + 16 * guard) * initial

R[0:20, 20:40] = np.eye(20)
R[0:20, 40:60] = np.eye(20)
R[60, 20:40] = -2.0
R[60, 40:60] = 2.0
b[20:40] = -eps
b[40:60] = -2.0 - eps

R[20:40, 0:20] = T0
R[40:60, 0:20] = T1

R[60:76, 76:92] = np.eye(16)
for j in range(15):
    R[76 + j + 1, 60 + j] = 1.0

V[:20, 0] = accept

# With only one active transition gate, deterministic state transfers,
# tape copies, and the output readout are exact floating-point copies.
# The following bounds cover the gate dot products plus bias.
gamma93 = sp.Rational(93, 2**53 - 93)
gate_roundoff = 8 * gamma93
final_error_bound = 16 * (2 * delta + gate_roundoff)
state_upper = 1 + 16 * guard + final_error_bound

assert guard > 2 * delta + gate_roundoff              # inactive gates stay zero
assert state_upper + 2 * delta - 2 - guard + gate_roundoff < 0  # wrong branch stays zero
assert 1 - final_error_bound - guard - 2 * delta - gate_roundoff > 0  # selected gate stays positive
assert state_upper + 2 * (1 + delta) + 2 + guard < 8   # gate roundoff bound is self-consistent
assert final_error_bound < sp.Rational(1, 10**7)

arrays = dict(U=U, c=c, W=R, b=b, V=V, d=d)
assert all(a.dtype == np.float64 and np.isfinite(a).all() for a in arrays.values())
assert sum(a.size for a in arrays.values()) == 10213
Path("/work").mkdir(parents=True, exist_ok=True)
np.savez("/work/answer.npz", **arrays)

report = {
    "encoding_condition_number": float(np.linalg.cond(E)),
    "max_exact_algebraic_decode_residual_bound": float(max(algebraic_bounds)),
    "uniform_decoded_bit_error_bound": float(delta),
    "guard": eps,
    "per_gate_roundoff_bound": float(gate_roundoff),
    "uniform_final_output_error_bound": float(final_error_bound),
    "method": "Exact rational coefficient residuals and uniform IEEE float64 rounding bounds; no forward evaluations."
}
Path("/work/compilation_bounds.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
print("Saved /work/answer.npz with exactly", list(arrays), "and 10213 float64 parameters.")
