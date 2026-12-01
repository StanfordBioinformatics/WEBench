# WHY: Compile the stated two-phase circuit and bound affine-decoding error
# over the entire Boolean cube using weight coefficients, without running a network.
import numpy as np
from fractions import Fraction as F
import json

T0 = np.asarray(W["transition_zero"], dtype=np.float64)
T1 = np.asarray(W["transition_one"], dtype=np.float64)
initial = np.asarray(W["initial"], dtype=np.float64)
accept = np.asarray(W["accept"], dtype=np.float64)
E = np.asarray(W["encoding"], dtype=np.float64)
offset = np.asarray(W["offset"], dtype=np.float64)

for T in (T0, T1):
    assert T.shape == (14, 14)
    assert np.all((T == 0) | (T == 1))
    assert np.all(T.sum(axis=1) == 1)
assert np.all((initial == 0) | (initial == 1)) and initial.sum() == 1
assert np.all((accept == 0) | (accept == 1))

# Layout: tape[0:32], state[32:46], delay[46:60], zero_gate[60:74].
S = slice(32, 46)
D = slice(46, 60)
Z = slice(60, 74)
bit_columns = 2 * np.arange(16)

U = np.zeros((16, 74), dtype=np.float64)
c = np.zeros(74, dtype=np.float64)
R = np.zeros((74, 74), dtype=np.float64)
b = np.zeros(74, dtype=np.float64)
V = np.zeros((74, 1), dtype=np.float64)
d = np.zeros(1, dtype=np.float64)

# Tape initialization: ReLU(4*x_i - 1), interleaved with zero spacers.
U[:, bit_columns] = 4.0 * np.linalg.solve(E, np.eye(16))
c[bit_columns] = -(offset @ U[:, bit_columns]) - 1.0
c[S] = initial

# A fixed one-position tape shift per recurrent step.
for j in range(31):
    R[j + 1, j] = 1.0

# D' = S; Z' = ReLU(S - tape[0]).
R[S, D] = np.eye(14)
R[S, Z] = np.eye(14)
R[0, Z] = -1.0

# S' = ReLU(D*T1 + Z*(T0-T1)).
R[D, S] = T1
R[Z, S] = T0 - T1
V[S, 0] = accept

# Exact dyadic arithmetic establishes that computing q=x@E+offset is exact:
# all terms are multiples of 1/16 and even absolute partial-sum bounds are small.
assert np.all(E * 16 == np.rint(E * 16))
assert np.all(offset * 16 == np.rint(offset * 16))
assert np.max(16 * (np.abs(offset) + np.abs(E).sum(axis=0))) < 2**52

def rational(x):
    return F.from_float(float(x))

Ef = [[rational(E[i, j]) for j in range(16)] for i in range(16)]
of = [rational(z) for z in offset]

# Full-cube interval bounds for the affine encoding, not point evaluations.
q_abs = []
for j in range(16):
    lo = of[j] + sum((min(Ef[i][j], F(0)) for i in range(16)), F(0))
    hi = of[j] + sum((max(Ef[i][j], F(0)) for i in range(16)), F(0))
    q_abs.append(max(abs(lo), abs(hi)))

# Conservative floating-point bound for the 16-term dot product plus bias.
unit_roundoff = F(1, 2**53)
gamma64 = 64 * unit_roundoff / (1 - 64 * unit_roundoff)
coefficient_bounds = []
total_bounds = []

for i, col in enumerate(bit_columns):
    uf = [rational(U[j, col]) for j in range(16)]
    cf = rational(c[col])
    constant_error = sum((of[j] * uf[j] for j in range(16)), F(0)) + cf + 1
    coefficient_error = []
    for k in range(16):
        value = sum((Ef[k][j] * uf[j] for j in range(16)), F(0))
        coefficient_error.append(value - (4 if k == i else 0))
    affine_bound = abs(constant_error) + sum(map(abs, coefficient_error), F(0))
    dot_magnitude = sum((q_abs[j] * abs(uf[j]) for j in range(16)), F(0))
    rounding_bound = gamma64 * (dot_magnitude + abs(cf))
    coefficient_bounds.append(affine_bound)
    total_bounds.append(affine_bound + rounding_bound)

epsilon = max(total_bounds)
assert epsilon < F(1, 4)
# Therefore each zero bit produces exactly 0 after ReLU, and each one bit > 2.75.
# All subsequent state arithmetic is integral, and tape shifts are exact copies.

payload = dict(U=U, c=c, W=R, b=b, V=V, d=d)
expected = {
    "U": (16, 74), "c": (74,), "W": (74, 74),
    "b": (74,), "V": (74, 1), "d": (1,)
}
for name, a in payload.items():
    assert a.shape == expected[name] and a.dtype == np.float64
    assert np.isfinite(a).all()
assert sum(a.size for a in payload.values()) == 6883

np.savez("/work/answer.npz", **payload)
certificate = {
    "encoding_condition_number": float(np.linalg.cond(E)),
    "max_exact_affine_coefficient_error_bound": float(max(coefficient_bounds)),
    "max_full_cube_decoding_error_bound_including_roundoff": float(epsilon),
    "decoding_error_bound_exact_fraction": str(epsilon),
    "network_executions": 0,
    "layout": {
        "0:32": "interleaved input tape, shifted once per step",
        "32:46": "one-hot DFA state at even steps; zero at odd steps",
        "46:60": "one-step delayed state",
        "60:74": "state retained only for a zero input bit"
    }
}
with open("/work/construction_certificate.json", "w") as f:
    json.dump(certificate, f, indent=2)

print("Saved /work/answer.npz")
print("Parameter count:", sum(a.size for a in payload.values()))
print("Encoding condition number:", certificate["encoding_condition_number"])
print("Exact affine coefficient-error bound:", float(max(coefficient_bounds)))
print("Full-cube decoding-error bound, including roundoff:", float(epsilon))
print("No network executions performed.")
