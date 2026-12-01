# WHY: Compile the stated circuit directly from the supplied arrays and certify
# its numerical error using coefficient bounds, without running any network.
import numpy as np
import sympy as sp
import json

src = W
T0 = np.asarray(src["transition_zero"])
T1 = np.asarray(src["transition_one"])
initial = np.asarray(src["initial"])
accept = np.asarray(src["accept"])
E = np.asarray(src["encoding"])
offset = np.asarray(src["offset"])

for T in (T0, T1):
    assert T.shape == (20, 20)
    assert np.all((T == 0) | (T == 1))
    assert np.all(T.sum(axis=1) == 1)
assert np.all((initial == 0) | (initial == 1)) and initial.sum() == 1
assert np.all((accept == 0) | (accept == 1))

def rational_matrix(a):
    return sp.Matrix([[sp.Rational(float(v)) for v in row] for row in a])

Er = rational_matrix(E)
orr = sp.Matrix([[sp.Rational(float(v)) for v in offset]])
inverse_exact = Er.inv()
D = np.array(inverse_exact.tolist(), dtype=np.float64)
Dr = rational_matrix(D)

# Bias cancels offset against the actual stored (rounded) inverse.
bias_exact = -(orr * Dr)
bit_bias = np.array([float(v) for v in bias_exact], dtype=np.float64)
br = sp.Matrix([[sp.Rational(float(v)) for v in bit_bias]])

U = np.zeros((16, 92), dtype=np.float64)
c = np.zeros(92, dtype=np.float64)
recurrent = np.zeros((92, 92), dtype=np.float64)
b = np.zeros(92, dtype=np.float64)
V = np.zeros((92, 1), dtype=np.float64)
d = np.zeros(1, dtype=np.float64)

S = slice(0, 20)
G0 = slice(20, 40)
G1 = slice(40, 60)
bit_columns = 60 + 2*np.arange(16)

U[:, bit_columns] = D
c[bit_columns] = bit_bias
c[S] = initial

recurrent[G0, S] = T0
recurrent[G1, S] = T1
recurrent[S, G0] = np.eye(20)
recurrent[S, G1] = np.eye(20)
recurrent[60, G0] = -2.0
recurrent[60, G1] = 2.0
b[G1] = -2.0

# R_j' = R_{j+1}; the final register cell receives zero.
recurrent[np.arange(61, 92), np.arange(60, 91)] = 1.0
V[S, 0] = accept

np.savez("/work/answer.npz", U=U, c=c, W=recurrent, b=b, V=V, d=d)

# Certificate, part 1: the fixed encoding is evaluated exactly on Boolean inputs.
assert all((16*v).q == 1 for v in Er)
assert all((16*v).q == 1 for v in orr)
encoding_numerator_bound = max(
    abs(16*orr[0, j]) + sum(abs(16*Er[i, j]) for i in range(16))
    for j in range(16)
)
assert encoding_numerator_bound < 2**53

q_abs_bounds = []
for j in range(16):
    lo = orr[0, j] + sum(min(Er[i, j], 0) for i in range(16))
    hi = orr[0, j] + sum(max(Er[i, j], 0) for i in range(16))
    q_abs_bounds.append(max(abs(lo), abs(hi)))

# Certificate, part 2: exact rational bounds for the stored decoder coefficients.
residual = Er*Dr - sp.eye(16)
bias_residual = orr*Dr + br
unit_roundoff = sp.Rational(1, 2**53)

def gamma(n):
    return n*unit_roundoff / (1 - n*unit_roundoff)

representation_bounds = []
decoded_bit_bounds = []
for j in range(16):
    lo = bias_residual[0, j] + sum(min(residual[i, j], 0) for i in range(16))
    hi = bias_residual[0, j] + sum(max(residual[i, j], 0) for i in range(16))
    representation_error = max(abs(lo), abs(hi))
    magnitude_bound = (
        sum(q_abs_bounds[i]*abs(Dr[i, j]) for i in range(16))
        + abs(br[0, j])
    )
    representation_bounds.append(representation_error)
    decoded_bit_bounds.append(representation_error + gamma(17)*magnitude_bound)

eta = max(decoded_bit_bounds)
assert eta < sp.Rational(1, 1000)

# Certificate, part 3: abstract l1-error recurrence, not hidden activations.
# At even times, S approximates a one-hot state and both gates are exactly zero.
# At odd times, S is exactly zero. The zero interleaved register cells preserve
# this alternation exactly. Copying register cells introduces no rounding.
delta = sp.Rational(0)
wrong_branch_upper_bounds = []
for _ in range(16):
    wrong_upper = -1 + delta + 2*eta + gamma(93)*(3 + delta + 2*eta)
    assert wrong_upper < 0
    wrong_branch_upper_bounds.append(wrong_upper)

    # Only the correct branch can be nonzero. ReLU is 1-Lipschitz.
    gate_roundoff = gamma(93)*(1 + delta + 80 + 40*eta)
    gate_error = delta + 40*eta + gate_roundoff

    # One-hot transition rows make the transition l1-nonexpansive.
    delta = gate_error + gamma(93)*(1 + gate_error)

output_error_bound = delta + gamma(93)*(1 + delta)
assert output_error_bound < sp.Rational(1, 10**7)

def upper_float(r):
    return float(np.nextafter(float(r), np.inf))

certificate = {
    "layout": {
        "state": [0, 19],
        "zero_branch": [20, 39],
        "one_branch": [40, 59],
        "interleaved_shift_register": [60, 91]
    },
    "encoding_condition_number": float(np.linalg.cond(E)),
    "decoder_representation_error_bound": upper_float(max(representation_bounds)),
    "decoded_bit_float64_error_bound": upper_float(eta),
    "final_output_float64_error_bound": upper_float(output_error_bound),
    "wrong_branch_preactivation_upper_bound": upper_float(max(wrong_branch_upper_bounds)),
    "network_evaluations": 0
}
with open("/work/certificate.json", "w") as f:
    json.dump(certificate, f, indent=2)
print(json.dumps(certificate, indent=2))
print("Saved /work/answer.npz")
