# WHY: Compile the supplied program algebraically and bound floating-point error over the full Boolean domain.
import json
from fractions import Fraction as F
import numpy as np

src = {k: np.asarray(v, dtype=np.float64) for k, v in W.items()}
T0, T1 = src["transition_zero"], src["transition_one"]
p, accept = src["initial"], src["accept"]
E, off = src["encoding"], src["offset"]
S, L = p.size, E.shape[0]
H = 2*S + L
assert (S, L, H) == (20, 16, 56)
assert all(np.all((t == 0) | (t == 1)) and np.all(t.sum(axis=1) == 1)
           for t in (T0, T1))
assert np.all((p == 0) | (p == 1)) and p.sum() == 1
assert np.all((accept == 0) | (accept == 1))

a = 17.0/16.0
margin = a - 1.0

# Desired initialization preactivation is x @ D + C.
# First two blocks process x[0]; the register starts with x[1:], then zero.
D = np.zeros((L, H), dtype=np.float64)
C = np.zeros(H, dtype=np.float64)
D[0, :S] = -a
D[0, S:2*S] = a
C[:S] = a*(p @ T0) - margin
C[S:2*S] = a*(p @ T1) - (2*a - 1)
D[1:, 2*S:2*S+L-1] = np.eye(L-1)

U = np.linalg.solve(E, D)
c = C - off @ U

R = np.zeros((H, H), dtype=np.float64)
b = np.zeros(H, dtype=np.float64)
for start in (0, S):
    R[start:start+S, :S] = a*T0
    R[start:start+S, S:2*S] = a*T1
R[2*S, :S] = -a
R[2*S, S:2*S] = a
b[:S] = -margin
b[S:2*S] = -(2*a - 1)
for j in range(L-1):
    R[2*S+j+1, 2*S+j] = 1.0

V = np.zeros((H, 1), dtype=np.float64)
V[:S, 0] = accept
V[S:2*S, 0] = accept
d = np.zeros(1, dtype=np.float64)
params = {"U": U, "c": c, "W": R, "b": b, "V": V, "d": d}
assert all(v.dtype == np.float64 and np.isfinite(v).all()
           for v in params.values())
np.savez("/work/answer.npz", **params)

# Exact rational analysis of the submitted initialization coefficients.
# This bounds affine residuals on the entire cube, not network evaluations.
def rat(v):
    return F.from_float(float(v))

Ef = [[rat(v) for v in row] for row in E]
Uf = [[rat(v) for v in row] for row in U]
of = [rat(v) for v in off]
cf = [rat(v) for v in c]
Q = [sum(abs(Ef[i][j]) for i in range(L)) + abs(of[j])
     for j in range(L)]

unit_roundoff = F(1, 2**53)
def gamma(n):
    return n*unit_roundoff/(1-n*unit_roundoff)

g_init = gamma(L+1)
residual_bounds = []
initial_bounds = []
for k in range(H):
    residual = [
        sum(Ef[i][j]*Uf[j][k] for j in range(L)) - rat(D[i, k])
        for i in range(L)
    ]
    constant = sum(of[j]*Uf[j][k] for j in range(L)) + cf[k] - rat(C[k])
    lo = constant + sum(min(F(0), v) for v in residual)
    hi = constant + sum(max(F(0), v) for v in residual)
    affine_error = max(abs(lo), abs(hi))
    weighted_q = sum(Q[j]*abs(Uf[j][k]) for j in range(L))
    # Encoding roundoff propagated through U, plus initialization roundoff.
    arithmetic_error = (
        g_init*weighted_q
        + g_init*((1+g_init)*weighted_q + abs(cf[k]))
    )
    residual_bounds.append(affine_error)
    initial_bounds.append(affine_error + arithmetic_error)

af, mf = rat(a), rat(margin)
state_error = max(initial_bounds[:2*S])
bit_error = max(initial_bounds[2*S:])
assert state_error < mf
assert bit_error < F(1, 2)
initial_state_error = state_error
g_recur = gamma(H+1)

# Inductively there is exactly one nonzero state unit.
# Register shifts copy values exactly. For any Boolean word, the next
# state preactivation error is bounded by the scalar recurrence below.
step_bounds = []
for _ in range(L-1):
    absolute_dot_and_bias = af*(2 + state_error + bit_error) + (2*af-1)
    state_error = (
        af*state_error + af*bit_error
        + g_recur*absolute_dot_and_bias
    )
    assert state_error < mf  # Every inactive state unit stays exactly zero.
    step_bounds.append(float(state_error))

output_error = state_error + gamma(H+1)*(1+state_error)
assert output_error < F(1, 10**7)

report = {
    "certificate": "full-domain algebraic and IEEE float64 roundoff bounds",
    "encoding_condition_number": float(np.linalg.cond(E)),
    "maximum_affine_residual_bound": float(max(residual_bounds)),
    "initial_state_error_bound": float(initial_state_error),
    "register_error_bound": float(bit_error),
    "recurrent_state_error_bounds": step_bounds,
    "inactive_preactivation_margin": float(mf),
    "final_output_error_bound": float(output_error),
    "network_evaluations_performed": 0,
    "parameter_count": int(sum(v.size for v in params.values())),
}
with open("/work/design_certificate.json", "w") as f:
    json.dump(report, f, indent=2)
print(json.dumps(report, indent=2))
print("Saved /work/answer.npz")
