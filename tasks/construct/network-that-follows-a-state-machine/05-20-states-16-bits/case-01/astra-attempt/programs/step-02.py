# WHY: Compile the stated two-phase circuit and bound its error uniformly
# over the Boolean cube using weight-derived affine and rounding bounds.
import json
import numpy as np
import sympy as sp

p = np.load("/work/program_arrays.npz")
T0, T1 = p["transition_zero"], p["transition_one"]
initial, accept = p["initial"], p["accept"]
E, offset = p["encoding"], p["offset"]

def rational_matrix(a):
    return sp.Matrix([[sp.Rational(float(v)) for v in row] for row in a])

Er = rational_matrix(E)
orr = rational_matrix(offset[None, :])
inverse_exact = Er.inv()
A = np.array(inverse_exact.tolist(), dtype=np.float64)
Ar = rational_matrix(A)
bias_exact = -orr * Ar
decode_bias = np.array(bias_exact.tolist(), dtype=np.float64).reshape(16)

# Layout: S[0:20], G0[20:40], G1[40:60], A[60:76], B[76:92].
S, G0, G1, RA, RB = 0, 20, 40, 60, 76
U = np.zeros((16, 92), dtype=np.float64)
c = np.zeros(92, dtype=np.float64)
Wr = np.zeros((92, 92), dtype=np.float64)
b = np.zeros(92, dtype=np.float64)
V = np.zeros((92, 1), dtype=np.float64)
d = np.zeros(1, dtype=np.float64)

U[:, RA:RA+16] = A
c[RA:RA+16] = decode_bias
c[S:S+20] = 0.5 * initial

# S' = G0 @ T0 + G1 @ T1.
Wr[G0:G0+20, S:S+20] = T0
Wr[G1:G1+20, S:S+20] = T1

# G0' = ReLU(S - A[0]); G1' = ReLU(S + A[0] - 1).
Wr[S:S+20, G0:G0+20] = np.eye(20)
Wr[S:S+20, G1:G1+20] = np.eye(20)
Wr[RA, G0:G0+20] = -1.0
Wr[RA, G1:G1+20] = 1.0
b[G1:G1+20] = -1.0

# A' = B; B'[i] = A[i+1], with zero padding.
Wr[RB:RB+16, RA:RA+16] = np.eye(16)
for i in range(15):
    Wr[RA+i+1, RB+i] = 1.0

V[S:S+20, 0] = 2.0 * accept
np.savez("/work/answer.npz", U=U, c=c, W=Wr, b=b, V=V, d=d)

# Exact rational residual of the stored float64 affine decoder.
R = Er * Ar - sp.eye(16)
r = orr * Ar + rational_matrix(decode_bias[None, :])
affine_bounds = []
for j in range(16):
    lo = r[0, j] + sum(min(sp.S.Zero, R[i, j]) for i in range(16))
    hi = r[0, j] + sum(max(sp.S.Zero, R[i, j]) for i in range(16))
    affine_bounds.append(np.nextafter(float(max(abs(lo), abs(hi))), np.inf))
affine_bounds = np.array(affine_bounds)

# Standard floating-point gamma bounds, with generous operation counts.
unit_roundoff = np.finfo(np.float64).eps / 2
def gamma(n):
    return n * unit_roundoff / (1 - n * unit_roundoff)

g_init = gamma(64)
q_abs_bound = np.sum(np.abs(E), axis=0) + np.abs(offset)
q_round_bound = g_init * q_abs_bound
decoded_error = (
    affine_bounds
    + q_round_bound @ np.abs(A)
    + g_init * ((q_abs_bound + q_round_bound) @ np.abs(A)
                + np.abs(decode_bias))
)
# Factor two covers rounding in evaluating these nonnegative bounds.
delta = 2.0 * float(np.max(decoded_error))

# ReLU does not increase the decoder error. Shift copies are exact.
# Assuming ||S||_1 <= .6 and delta < .01, the wrong gate bank stays
# strictly negative. The selected bank changes each coordinate by at
# most delta plus its rounding error. Transition matrices contract l1.
g_rec = gamma(256)
gate_round_bound = 2.7 * g_rec
transition_round_l1 = 20 * 0.7 * g_rec
per_bit_error = 20 * delta + 20 * gate_round_bound + transition_round_l1
state_error_bound = 16 * per_bit_error
output_error_bound = 2 * state_error_bound + 1.2 * g_rec

assert delta < 0.01
assert 20 * delta + 20 * gate_round_bound < 0.1
assert state_error_bound < 0.1  # Closes the ||S||_1 <= .6 induction.
assert output_error_bound < 1e-7
assert all(a.dtype == np.float64 for a in (U, c, Wr, b, V, d))
assert sum(a.size for a in (U, c, Wr, b, V, d)) == 10213

certificate = {
    "exact_affine_decoder_error_bound": float(np.max(affine_bounds)),
    "floating_point_decoder_error_bound": delta,
    "state_l1_error_bound_after_16_bits": state_error_bound,
    "uniform_output_error_bound": output_error_bound,
}
with open("/work/analytic_certificate.json", "w") as f:
    json.dump(certificate, f, indent=2)
print(json.dumps(certificate, indent=2))
print("Wrote /work/answer.npz; no network evaluations were performed.")
