# WHY: C1 — Compile the supplied automaton directly into weights and certify
# a whole-domain floating-point error bound using exact rational arithmetic.
import numpy as np
from fractions import Fraction as F
import json

src = np.load("/work/supplied_arrays.npz")
T0 = src["transition_zero"]
T1 = src["transition_one"]
initial = src["initial"]
accept = src["accept"]
E = src["encoding"]
offset = src["offset"]
S, L = 10, 14
H = 2*S + L

for T in (T0, T1):
    assert np.all((T == 0) | (T == 1))
    assert np.all(T.sum(axis=1) == 1)
assert np.all((initial == 0) | (initial == 1)) and initial.sum() == 1
assert np.all((accept == 0) | (accept == 1))

# Desired initialization before ReLU: x @ A + k.
# The first two blocks consume x[0]; the remaining block stores all bits.
s0 = initial @ T0
s1 = initial @ T1
A = np.zeros((L, H), dtype=np.float64)
k = np.zeros(H, dtype=np.float64)
A[0, :S] = -s0
A[0, S:2*S] = s1
A[:, 2*S:] = np.eye(L)
k[:S] = s0
U = np.linalg.solve(E, A)
c = k - offset @ U

R = np.zeros((H, H), dtype=np.float64)
b = np.zeros(H, dtype=np.float64)
R[:S, :S] = T0
R[S:2*S, :S] = T0
R[:S, S:2*S] = T1
R[S:2*S, S:2*S] = T1
R[2*S + 1, :S] = -1
R[2*S + 1, S:2*S] = 1
b[S:2*S] = -1
for j in range(L - 1):
    R[2*S + j + 1, 2*S + j] = 1

V = np.zeros((H, 1), dtype=np.float64)
V[:S, 0] = accept
V[S:2*S, 0] = accept
d = np.zeros(1, dtype=np.float64)
np.savez("/work/answer.npz", U=U, c=c, W=R, b=b, V=V, d=d)

# Exact arithmetic on stored weights; no inputs or activations are evaluated.
fq = lambda v: F.from_float(float(v))
EF = [[fq(v) for v in row] for row in E]
UF = [[fq(v) for v in row] for row in U]
AF = [[fq(v) for v in row] for row in A]
of = [fq(v) for v in offset]
cf = [fq(v) for v in c]
kf = [fq(v) for v in k]

# Affine coefficient residuals, exact for the saved binary64 weights.
residual = []
for j in range(H):
    r = sum(
        abs(sum(EF[i][m] * UF[m][j] for m in range(L)) - AF[i][j])
        for i in range(L)
    )
    r += abs(sum(of[m] * UF[m][j] for m in range(L)) + cf[j] - kf[j])
    residual.append(r)

# Conservative dot-product-plus-bias roundoff allowances:
# 32 operations for length 14, 72 for length 34.
unit_roundoff = F(1, 2**53)
gamma = lambda n: n * unit_roundoff / (1 - n * unit_roundoff)
g_init, g_rec = gamma(32), gamma(72)

# Bounds hold for every x in [0,1]^14.
q_abs = [sum(abs(EF[i][m]) for i in range(L)) + abs(of[m])
         for m in range(L)]
q_error = [g_init * v for v in q_abs]
init_error = []
for j in range(H):
    propagated_q_error = sum(q_error[m] * abs(UF[m][j]) for m in range(L))
    arithmetic_magnitude = (
        sum((q_abs[m] + q_error[m]) * abs(UF[m][j]) for m in range(L))
        + abs(cf[j])
    )
    init_error.append(
        residual[j] + propagated_q_error + g_init * arithmetic_magnitude
    )

state_error = sum(init_error[:2*S])
initial_state_error = state_error
bit_error = max(init_error[2*S:])

# Bit-register updates are exact copies. Each state-input coordinate has
# two outgoing unit weights, so its induced l1 amplification is at most 2.
# The ideal state has l1 norm 1; every ideal queued bit is at most 1.
for _ in range(L - 1):
    arithmetic_magnitude = (
        2 * (1 + state_error) + 2*S * (1 + bit_error) + S
    )
    state_error = (
        2 * state_error + 2*S * bit_error
        + g_rec * arithmetic_magnitude
    )
output_error = state_error + g_rec * (1 + state_error)
assert output_error < F(1, 10**7)

up = lambda v: float(np.nextafter(float(v), np.inf))
report = {
    "maximum_affine_coefficient_residual_bound": up(max(residual)),
    "initial_state_l1_error_bound": up(initial_state_error),
    "bit_register_error_bound": up(bit_error),
    "final_output_absolute_error_bound": up(output_error),
    "parameters": sum(a.size for a in (U, c, R, b, V, d)),
    "network_evaluations": 0,
}
print(json.dumps(report, indent=2))
with open("/work/construction_certificate.json", "w") as f:
    json.dump(report, f, indent=2)
print("Saved /work/answer.npz")
