# WHY: Construct the tied circuit algebraically from the supplied weights,
# then certify its numerical error using domain-wide bounds, not input runs.
import numpy as np
from fractions import Fraction as F

p = np.load("/work/program_arrays.npz")
T0, T1 = p["transition_zero"], p["transition_one"]
initial, accept = p["initial"], p["accept"]
E, offset = p["encoding"], p["offset"]

for T in (T0, T1):
    assert np.all((T == 0) | (T == 1))
    assert np.all(T.sum(axis=1) == 1)
assert np.all((initial == 0) | (initial == 1)) and initial.sum() == 1
assert np.all((accept == 0) | (accept == 1))

# Layout: queue 0:28; state 28:38; zero gates 38:48; one gates 48:58.
U = np.zeros((14, 58), dtype=np.float64)
c = np.zeros(58, dtype=np.float64)
R = np.zeros((58, 58), dtype=np.float64)
b = np.zeros(58, dtype=np.float64)
V = np.zeros((58, 1), dtype=np.float64)
d = np.zeros(1, dtype=np.float64)

A = 2.0 * np.linalg.inv(E)
decode_bias = -(offset @ A)
U[:, 0:28:2] = A
c[0:28:2] = decode_bias
c[1:28:2] = 1.0
c[28:38] = initial

# Shift the queue one place per recurrent step.
R[np.arange(1, 28), np.arange(27)] = 1.0

# s' = g_zero T0 + g_one T1.
R[38:48, 28:38] = T0
R[48:58, 28:38] = T1

# g_zero' = ReLU(s - queue_head).
R[np.arange(28, 38), np.arange(38, 48)] = 1.0
R[0, 38:48] = -1.0

# g_one' = ReLU(s + queue_head - 2).
R[np.arange(28, 38), np.arange(48, 58)] = 1.0
R[0, 48:58] = 1.0
b[48:58] = -2.0
V[28:38, 0] = accept

weights = dict(U=U, c=c, W=R, b=b, V=V, d=d)
assert all(a.dtype == np.float64 and np.isfinite(a).all()
           for a in weights.values())

# Exact rational analysis of the stored floating-point coefficients.
Ef = [[F(float(v)) for v in row] for row in E]
Af = [[F(float(v)) for v in row] for row in A]
of = [F(float(v)) for v in offset]
cf = [F(float(v)) for v in decode_bias]
u = F(1, 2**53)
def gamma(n):
    return n*u / (1-n*u)

g15, g59 = gamma(15), gamma(59)
q_magnitude = [
    sum(abs(Ef[i][j]) for i in range(14)) + abs(of[j])
    for j in range(14)
]
residual_bounds = []
queue_error_bounds = []
for j in range(14):
    # For every Boolean x:
    # |x(EA-2I) + offset A + decode_bias| <= residual.
    residual = abs(sum(of[k]*Af[k][j] for k in range(14)) + cf[j])
    for i in range(14):
        residual += abs(
            sum(Ef[i][k]*Af[k][j] for k in range(14))
            - (2 if i == j else 0)
        )
    magnitude = sum(q_magnitude[k]*abs(Af[k][j]) for k in range(14))
    # Encoding rounding, followed by initialization rounding.
    delta = (
        residual
        + g15*magnitude
        + g15*((1+g15)*magnitude + abs(cf[j]))
    )
    residual_bounds.append(residual)
    queue_error_bounds.append(delta)

delta = max(queue_error_bounds)

# This loop propagates a uniform error bound, not network activations.
# Separator gates and odd-step states are exactly zero.
# At an active step, the wrong branch has a margin of nearly one.
# The selected gate is 1-Lipschitz; each transition preserves l1 mass.
state_error = F(0)
for _ in range(14):
    assert state_error + delta + 6*g59 < 1
    gate_error = state_error + 10*delta + 60*g59
    state_error = gate_error + g59*(1+gate_error)
output_error = state_error + g59*(1+state_error)
assert output_error < F(1, 10**7)

np.savez("/work/answer.npz", **weights)

print("CONSTRUCTION_CERTIFICATE")
print("Maximum affine coefficient residual bound:",
      float(max(residual_bounds)))
print("Uniform queue-value error bound:", float(delta))
print("Uniform final output absolute-error bound:", float(output_error))
print("Parameters:", sum(a.size for a in weights.values()))
print("Saved /work/answer.npz")
print("No network evaluations or example-based fitting were performed.")
