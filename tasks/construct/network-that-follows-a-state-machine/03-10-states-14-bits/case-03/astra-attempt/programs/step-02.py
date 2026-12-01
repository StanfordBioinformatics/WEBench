# WHY: compile_and_certify — construct weights from the stated circuit and certify algebraic/roundoff bounds using only supplied weights.
import numpy as np
from fractions import Fraction as F
from pathlib import Path

T0 = np.asarray(W["transition_zero"], dtype=np.float64)
T1 = np.asarray(W["transition_one"], dtype=np.float64)
initial = np.asarray(W["initial"], dtype=np.float64)
accept = np.asarray(W["accept"], dtype=np.float64)
E = np.asarray(W["encoding"], dtype=np.float64)
offset = np.asarray(W["offset"], dtype=np.float64)

for T in (T0, T1):
    assert np.all((T == 0) | (T == 1))
    assert np.all(T.sum(axis=1) == 1)
assert np.all((initial == 0) | (initial == 1)) and initial.sum() == 1
assert np.all((accept == 0) | (accept == 1))

# Layout: register 0:28; state 28:38; zero-branches 38:48; one-branches 48:58.
R = np.repeat(np.eye(14, dtype=np.float64), 2, axis=1)
U = np.zeros((14, 58), dtype=np.float64)
U[:, :28] = np.linalg.solve(E, R)
c = np.zeros(58, dtype=np.float64)
c[:28] = -(offset @ U[:, :28])
c[28:38] = initial

rec = np.zeros((58, 58), dtype=np.float64)
b = np.zeros(58, dtype=np.float64)
for j in range(27):
    rec[j + 1, j] = 1.0
rec[28:38, 38:48] = np.eye(10)
rec[28:38, 48:58] = np.eye(10)
rec[0, 38:48] = -1.0
rec[0, 48:58] = 1.0
b[48:58] = -1.0
rec[38:48, 28:38] = T0
rec[48:58, 28:38] = T1

V = np.zeros((58, 1), dtype=np.float64)
V[28:38, 0] = accept
d = np.zeros(1, dtype=np.float64)

Path("/work").mkdir(exist_ok=True)
np.savez("/work/answer.npz", U=U, c=c, W=rec, b=b, V=V, d=d)

# Exact rational analysis of the actual stored float64 coefficients.
f = lambda x: F.from_float(float(x))
Ef = [[f(v) for v in row] for row in E]
Uf = [[f(v) for v in row] for row in U[:, :28]]
of = [f(v) for v in offset]
cf = [f(v) for v in c[:28]]
qabs = [sum(abs(Ef[i][j]) for i in range(14)) + abs(of[j])
        for j in range(14)]

# Twice the usual float64 unit roundoff, for a conservative standard gamma bound.
eps = F(1, 2**52)
gamma = lambda n: n * eps / (1 - n * eps)
g15, g59 = gamma(15), gamma(59)
qerr = [g15 * a for a in qabs]
affine_bounds = []
decode_bounds = []
for k in range(28):
    residual = sum(
        abs(sum(Ef[i][j] * Uf[j][k] for j in range(14)) - f(R[i, k]))
        for i in range(14)
    )
    residual += abs(sum(of[j] * Uf[j][k] for j in range(14)) + cf[k])
    propagated_q_error = sum(qerr[j] * abs(Uf[j][k]) for j in range(14))
    init_abs_sum = sum((qabs[j] + qerr[j]) * abs(Uf[j][k])
                       for j in range(14)) + abs(cf[k])
    affine_bounds.append(residual)
    decode_bounds.append(residual + propagated_q_error + g15 * init_abs_sum)

e = max(decode_bounds)
# Register shifts copy one nonzero term exactly, so their error remains <= e.
# Assuming state/branch l1 mass <= 2 and register head <= 2:
# branch rounding <= 54*g59, state rounding <= 2*g59.
# State error satisfies S[t+2] <= 2*S[t] + 20*e + 56*g59.
increment = 20 * e + 56 * g59
state_error = (2**14 - 1) * increment
branch_error = 2 * state_error + 20 * e + 54 * g59
assert e < 1 and state_error < 1 and branch_error < 1  # closes the mass-bound induction
output_error = state_error + 2 * g59
assert output_error < F(1, 10**7)

def upper_float(x):
    return np.nextafter(float(x), np.inf)

print("Saved /work/answer.npz")
print("Parameters:", sum(a.size for a in (U, c, rec, b, V, d)))
print("Exact affine residual, cube bound:", upper_float(max(affine_bounds)))
print("Initialization absolute error bound:", upper_float(e))
print("Final output absolute error bound:", upper_float(output_error))
print("No network evaluations performed.")

Path("/work/certificate.txt").write_text(
    "Circuit: duplicated-bit shift register, alternating state and branch banks.\n"
    f"Affine residual bound: {upper_float(max(affine_bounds)):.17g}\n"
    f"Initialization error bound: {upper_float(e):.17g}\n"
    f"Output error bound: {upper_float(output_error):.17g}\n"
    "Bounds cover all Boolean inputs; no network evaluations were used.\n"
)
