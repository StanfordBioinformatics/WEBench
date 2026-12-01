# WHY: Compile the DFA algebraically, certify a uniform numerical-error bound,
# and prepare specification-only probes. This block does not run a network.
import os
import json
from fractions import Fraction
import numpy as np

os.makedirs("/work", exist_ok=True)
E = np.array(W["encoding"], dtype=np.float64)
o = np.array(W["offset"], dtype=np.float64)
T0 = np.array(W["transition_zero"], dtype=np.float64)
T1 = np.array(W["transition_one"], dtype=np.float64)
initial = np.array(W["initial"], dtype=np.float64)
accept = np.array(W["accept"], dtype=np.float64)

for T in (T0, T1):
    assert np.all((T == 0) | (T == 1))
    assert np.all(T.sum(axis=1) == 1)
assert np.all((initial == 0) | (initial == 1)) and initial.sum() == 1
assert np.all((accept == 0) | (accept == 1))

# Hidden layout: memory 0:28, state 28:38, zero gates 38:48, one gates 48:58.
# The desired unencoded initialization has duplicated input bits.
A = np.zeros((14, 58), dtype=np.float64)
for i in range(14):
    A[i, 2*i:2*i+2] = 1.0
a0 = np.zeros(58, dtype=np.float64)
a0[28:38] = initial
U = np.linalg.solve(E, A)
c = a0 - o @ U

R = np.zeros((58, 58), dtype=np.float64)
b = np.zeros(58, dtype=np.float64)
R[np.arange(1, 28), np.arange(27)] = 1.0
R[38:48, 28:38] = T0
R[48:58, 28:38] = T1
R[28:38, 38:48] = np.eye(10)
R[28:38, 48:58] = np.eye(10)
R[0, 38:48] = -2.0
R[0, 48:58] = 2.0
b[48:58] = -2.0

V = np.zeros((58, 1), dtype=np.float64)
V[28:38, 0] = accept
d = np.zeros(1, dtype=np.float64)

assert np.array_equal(U[:, 28:], np.zeros((14, 30)))
assert np.array_equal(c[28:], a0[28:])

# Exact rational analysis of the affine decoder residual over the whole cube.
# This bounds coefficients and offsets, not activations at particular inputs.
F = lambda z: Fraction.from_float(float(z))
Ef = [[F(E[i, k]) for k in range(14)] for i in range(14)]
of = [F(z) for z in o]
residual_bounds = np.zeros(28)
for j in range(28):
    uj = [F(U[k, j]) for k in range(14)]
    residual_offset = sum((of[k] * uj[k] for k in range(14)), Fraction(0)) + F(c[j])
    coeff = [
        sum((Ef[i][k] * uj[k] for k in range(14)), Fraction(0)) - F(A[i, j])
        for i in range(14)
    ]
    lo = residual_offset + sum((v for v in coeff if v < 0), Fraction(0))
    hi = residual_offset + sum((v for v in coeff if v > 0), Fraction(0))
    residual_bounds[j] = np.nextafter(float(max(abs(lo), abs(hi))), np.inf)

# Use twice the usual unit roundoff, plus slack for evaluation of the bounds.
u = np.finfo(np.float64).eps
def gamma(n):
    return n*u / (1.0 - n*u)

q_abs = np.abs(E).sum(axis=0) + np.abs(o)
q_error = gamma(15) * q_abs
abs_Umem = np.abs(U[:, :28])
decoder_bounds = (
    residual_bounds
    + q_error @ abs_Umem
    + gamma(15) * ((q_abs + q_error) @ abs_Umem + np.abs(c[:28]))
)
memory_error = 1.02 * float(decoder_bounds.max()) + 1e-300

# Uniform L1 error envelopes, not network execution.
# Memory shifting is an exact copy. The ideal state and gate blocks each
# have L1 norm at most 1. Stochastic transition rows do not amplify L1 error.
state_error = 0.0
gate_error = 0.0
max_wrong_gate_preactivation_bound = -np.inf
for step in range(28):
    wrong_gate_bound = (
        -1.0 + state_error + 2.0*memory_error
        + gamma(59)*(5.0 + state_error + 2.0*memory_error)
    )
    assert wrong_gate_bound < 0.0
    max_wrong_gate_preactivation_bound = max(
        max_wrong_gate_preactivation_bound, wrong_gate_bound
    )
    next_state_error = gate_error + gamma(59)*(1.0 + gate_error)
    next_gate_error = (
        state_error + 20.0*memory_error
        + gamma(59)*(41.0 + state_error + 20.0*memory_error)
    )
    state_error, gate_error = next_state_error, next_gate_error

output_error_bound = 1.02 * (
    state_error + gamma(59)*(1.0 + state_error)
)
assert output_error_bound < 1e-7

np.savez("/work/answer.npz", U=U, c=c, W=R, b=b, V=V, d=d)
report = {
    "exact_affine_residual_bound": float(residual_bounds.max()),
    "uniform_memory_error_bound": memory_error,
    "uniform_output_error_bound": output_error_bound,
    "wrong_gate_preactivation_upper_bound": max_wrong_gate_preactivation_bound,
}
with open("/work/construction_report.json", "w") as f:
    json.dump(report, f, indent=2)
print(json.dumps(report, indent=2))
print("Saved /work/answer.npz")

# Fixed probes for a later EXECUTE call; expected values come only from
# directly interpreting the supplied finite-state program.
rng = np.random.default_rng(1714)
probes = np.vstack([
    np.zeros((1, 14), dtype=np.int64),
    np.ones((1, 14), dtype=np.int64),
    (np.arange(14) % 2)[None, :],
    (1 - np.arange(14) % 2)[None, :],
    rng.integers(0, 2, size=(12, 14)),
]).astype(np.float64)
next0 = T0.argmax(axis=1)
next1 = T1.argmax(axis=1)
expected = []
for word in probes.astype(np.int64):
    state = int(initial.argmax())
    for bit in word:
        state = int(next1[state] if bit else next0[state])
    expected.append(float(accept[state]))
np.save("/work/probe_inputs.npy", probes)
np.save("/work/probe_expected.npy", np.array(expected))
print("Prepared 16 probes; specification outputs:", expected)
