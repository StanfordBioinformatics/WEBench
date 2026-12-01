# WHY: GLOBAL-BOUND analysis: use exact rational arithmetic on the saved weights
# and domain-wide rounding bounds to certify all Boolean inputs without
# computing network outputs or hidden activations for any specific input.
import numpy as np
import json
from fractions import Fraction as F

with np.load("/work/_public.npz", allow_pickle=False) as f:
    E = f["encoding"]
    offset = f["offset"]
    T0 = f["transition_zero"]
    T1 = f["transition_one"]
    initial = f["initial"]
    accept = f["accept"]
with np.load("/work/answer.npz", allow_pickle=False) as f:
    U, c, W, b, V, d = (f[k] for k in ("U", "c", "W", "b", "V", "d"))

S, L, H, R = 14, 16, 44, 28
A = np.zeros((L, H))
a = np.zeros(H)
A[0, :S] = -2
A[0, S:R] = 2
A[:, R:] = np.eye(L)
a[:S] = initial @ T0
a[S:R] = initial @ T1 - 2

# Verify the recurrent and output tensors against the stated mechanism.
expected_W = np.zeros((H, H))
expected_W[:S, :S] = T0
expected_W[S:R, :S] = T0
expected_W[:S, S:R] = T1
expected_W[S:R, S:R] = T1
expected_W[R+1, :S] = -2
expected_W[R+1, S:R] = 2
for k in range(L-1):
    expected_W[R+k+1, R+k] = 1
expected_b = np.zeros(H)
expected_b[S:R] = -2
assert np.array_equal(W, expected_W)
assert np.array_equal(b, expected_b)
assert np.array_equal(V[:, 0], np.concatenate([accept, accept, np.zeros(L)]))
assert np.array_equal(d, np.zeros(1))

def rational_matrix(M):
    return [[F(float(v)) for v in row] for row in M]

EF = rational_matrix(E)
UF = rational_matrix(U)
oF = [F(float(v)) for v in offset]
cF = [F(float(v)) for v in c]

# Encoding is exact on Boolean inputs: all terms are small multiples of 1/16.
assert all((v*16).denominator == 1 for row in EF for v in row)
assert all((v*16).denominator == 1 for v in oF)
q_abs = [abs(oF[k]) + sum(abs(EF[i][k]) for i in range(L))
         for k in range(L)]
assert max(q_abs) < 2**40

# Conservative IEEE float64 bound covering every dot product here.
gamma = F(128, 2**53 - 128)
residuals, deltas = [], []
for j in range(H):
    residual = abs(sum(oF[k]*UF[k][j] for k in range(L))
                   + cF[j] - F(float(a[j])))
    for i in range(L):
        residual += abs(sum(EF[i][k]*UF[k][j] for k in range(L))
                        - F(float(A[i, j])))
    rounding = gamma * (sum(q_abs[k]*abs(UF[k][j]) for k in range(L))
                        + abs(cF[j]))
    residuals.append(residual)
    deltas.append(residual + rounding)

# ReLU is nonexpansive; the initial inactive block has negative margin >= 1.
assert max(deltas[:R]) < 1
initial_state_error = max(sum(deltas[:S]), sum(deltas[S:R]))
register_error = max(deltas[R:])

# The register is subsequently copied exactly.
# If state error <= 1/4 and register error <= 1/8, the absolute sum
# of terms in any state preactivation is < 6.
rounding_per_state_unit = 6*gamma
final_state_error = initial_state_error + (L-1)*(
    2*S*register_error + S*rounding_per_state_unit
)
assert register_error < F(1, 8)
assert final_state_error < F(1, 4)

# This establishes by induction that every inactive branch stays exactly zero.
inactive_margin = 1 - (final_state_error + 2*register_error
                       + rounding_per_state_unit)
assert inactive_margin > 0

output_error_bound = final_state_error + gamma*(1 + final_state_error)
assert output_error_bound < F(1, 10**7)

report = {
    "max_exact_affine_residual_bound": float(max(residuals)),
    "initial_state_l1_error_bound": float(initial_state_error),
    "register_linf_error_bound": float(register_error),
    "final_state_l1_error_bound": float(final_state_error),
    "inactive_branch_margin_lower_bound": float(inactive_margin),
    "all_inputs_output_error_bound": float(output_error_bound),
    "domain_size": 2**L,
    "forward_evaluations_performed": 0,
}
print(json.dumps(report, indent=2))
with open("/work/global_bound.json", "w") as f:
    json.dump(report, f, indent=2)
print("GLOBAL-BOUND certificate passed.")
