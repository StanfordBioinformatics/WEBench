# WHY: Build-and-bound: compile the stated two-phase circuit, then bound its all-domain float64 error using exact rational weight arithmetic.
import os
from fractions import Fraction as F
import numpy as np

data = W
T0 = np.array(data["transition_zero"], dtype=np.float64)
T1 = np.array(data["transition_one"], dtype=np.float64)
initial = np.array(data["initial"], dtype=np.float64)
accept = np.array(data["accept"], dtype=np.float64)
E = np.array(data["encoding"], dtype=np.float64)
offset = np.array(data["offset"], dtype=np.float64)

assert all(np.all((T == 0) | (T == 1)) and np.all(T.sum(axis=1) == 1)
           for T in (T0, T1))
assert np.all((initial == 0) | (initial == 1)) and initial.sum() == 1
assert np.all((accept == 0) | (accept == 1))

# Units 0:24: x0,x0,x1,x1,...,x11,x11, shifted one position per step.
# Units 24:31: main row state s.
# Units 31:38 and 38:45: zero-bit and one-bit gated state branches.
tape = slice(0, 24)
state = slice(24, 31)
zero = slice(31, 38)
one = slice(38, 45)

input_map = np.zeros((12, 45), dtype=np.float64)
input_map[np.arange(24) // 2, np.arange(24)] = 1.0
ideal_constant = np.zeros(45, dtype=np.float64)
ideal_constant[state] = initial

U = np.linalg.solve(E, input_map)
c = ideal_constant - offset @ U

recurrent = np.zeros((45, 45), dtype=np.float64)
b = np.zeros(45, dtype=np.float64)
recurrent[np.arange(1, 24), np.arange(23)] = 1.0
recurrent[zero, state] = T0
recurrent[one, state] = T1
recurrent[state, zero] = np.eye(7)
recurrent[state, one] = np.eye(7)
recurrent[0, zero] = -1.0
recurrent[0, one] = 1.0
b[one] = -1.0

V = np.zeros((45, 1), dtype=np.float64)
V[state, 0] = accept
d = np.zeros(1, dtype=np.float64)

os.makedirs("/work", exist_ok=True)
np.savez("/work/answer.npz", U=U, c=c, W=recurrent, b=b, V=V, d=d)

# Static proof of the logical circuit:
# Initially s=initial and both branches vanish.
# On odd steps s vanishes, and the tape head selects exactly one branch:
#   zero'=ReLU(s-head), one'=ReLU(s+head-1).
# On even steps branches vanish and s'=zero@T0+one@T1.
# Consequently step 24 holds the state after all 12 bits.
# Every ideal hidden coordinate is always 0 or 1.

# q=x@E+offset is exact in float64 throughout the Boolean cube:
# all supplied coefficients are small multiples of 1/8.
assert np.all(E * 8 == np.rint(E * 8))
assert np.all(offset * 8 == np.rint(offset * 8))
assert np.max(np.sum(np.abs(E * 8), axis=0) + np.abs(offset * 8)) < 2**52

EF = [[F(float(v)) for v in row] for row in E]
UF = [[F(float(v)) for v in row] for row in U]
oF = [F(float(v)) for v in offset]
cF = [F(float(v)) for v in c]
qbound = [abs(oF[i]) + sum(abs(EF[k][i]) for k in range(12))
          for i in range(12)]
gamma_init = F(32, 2**53 - 32)  # Conservative operation count.
gamma_step = F(96, 2**53 - 96)

affine_error = []
delta = []
for j in range(45):
    bias_residual = cF[j] + sum(oF[i] * UF[i][j] for i in range(12))
    bias_residual -= F(float(ideal_constant[j]))
    coefficient_bound = F(0)
    for k in range(12):
        r = sum(EF[k][i] * UF[i][j] for i in range(12))
        r -= F(float(input_map[k, j]))
        coefficient_bound += abs(r)
    exact_bound = abs(bias_residual) + coefficient_bound
    arithmetic_bound = gamma_init * (
        sum(qbound[i] * abs(UF[i][j]) for i in range(12)) + abs(cF[j])
    )
    affine_error.append(exact_bound)
    delta.append(exact_bound + arithmetic_bound)

# Propagate error enclosures only, not outputs or hidden activations.
assert np.all(recurrent == np.rint(recurrent))
incoming = [
    [(i, int(abs(recurrent[i, j])))
     for i in range(45) if recurrent[i, j] != 0]
    for j in range(45)
]
initial_error_bound = max(delta)
for _ in range(24):
    next_delta = []
    for j in range(45):
        propagated = sum((weight * delta[i] for i, weight in incoming[j]), F(0))
        ideal_magnitude_bound = sum(weight for _, weight in incoming[j])
        roundoff = gamma_step * (
            ideal_magnitude_bound + propagated + F(float(abs(b[j])))
        )
        next_delta.append(propagated + roundoff)
    delta = next_delta

readout_weights = [F(float(abs(v))) for v in V[:, 0]]
readout_error = sum((delta[i] * readout_weights[i] for i in range(45)), F(0))
output_bound = readout_error + gamma_step * (
    sum(readout_weights) + readout_error + F(float(abs(d[0])))
)
assert output_bound < F(1, 10_000_000)

print("Saved /work/answer.npz")
print("Parameters:", sum(a.size for a in [U, c, recurrent, b, V, d]))
print("Maximum exact affine reconstruction-error bound:", float(max(affine_error)))
print("Maximum initialization-error bound:", float(initial_error_bound))
print("All-domain final absolute-error bound:", float(output_bound))
print("No network forward evaluations were performed.")
