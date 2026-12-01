# WHY: Derive periods/phases from the source mechanism, without evaluating
# any network transition, and write the resulting eight-unit construction.
import numpy as np
from sympy.ntheory.modular import crt

A, B = W["W"], W["b"]

def verify_row(row, expected, bias):
    v = np.zeros(19)
    for col, value in expected.items():
        v[col] = value
    assert np.array_equal(A[row], v)
    assert B[row] == bias

# Verify the relevant source equations directly against the weights.
verify_row(11, {11: 1, 1: -56}, 1)
verify_row(1, {11: 1/8, 1: -7}, -1/2)
verify_row(3, {3: 1, 6: -13/8}, 2)
verify_row(6, {3: 8, 6: -13}, -160)
verify_row(12, {12: 1, 17: -1152}, 16)
verify_row(17, {12: 1/128, 17: -9}, -3/4)
verify_row(2, {6: 1/256, 17: 1/2}, -1/16)
verify_row(13, {13: 1, 2: 32, 5: -320}, 0)
verify_row(5, {13: 1/64, 2: 1/2, 5: -5}, -1/8)
verify_row(10, {1: 64, 5: 256}, -8)
verify_row(15, {15: 1, 10: 1/8, 18: -14}, 0)
verify_row(18, {15: 1/2, 10: 1/16, 18: -7}, -3)

# Normalized clocks:
# x+ = relu(x-P*p+1), p+ = relu(x-P*p+3-P).
# On x in {0,...,P-1}, p=1[x=P-1], this is a cyclic counter.
initial = W["h0"]
phase_A = (7-1-int(initial[11])) % 7
phase_D = (13-1-int(initial[3]/2)) % 13
phase_C = (9-1-int(initial[12]/16)) % 9
assert all(initial[i] == 0 for i in [1, 6, 17, 2, 5, 10, 18])

# Coincidence gates introduce one source-step delay.
coincidence_CD, period_E = map(int, crt([13, 9], [phase_D, phase_C]))
phase_E = coincidence_CD + 1

# Event counter:
# x+ = relu(x+u-m*p), p+ = relu(x+u-m*p-(m-1)).
# Its residual x-m*p counts incoming pulses modulo m.
initial_M = int(initial[13]/2)
period_M = 5 * period_E
phase_M = phase_E + (5-initial_M-1)*period_E + 1

coincidence_AM, period_F = map(int, crt([7, period_M], [phase_A, phase_M]))
phase_F = coincidence_AM + 1

initial_T = int(initial[15])
period_T = 7 * period_F
phase_T = phase_F + (7-initial_T-1)*period_F + 1

periods = [period_T, period_F, period_E, period_M]
source_phases = [phase_T, phase_F, phase_E, phase_M]
amplitudes = [2, 1, 1, 1]
target_phases = [(q * pow(4, -1, p)) % p
                 for p, q in zip(periods, source_phases)]
assert all(0 < q < p for p, q in zip(periods, source_phases))

out_W = np.zeros((8, 8), dtype=np.float64)
out_b = np.zeros(8, dtype=np.float64)
out_V = np.zeros((4, 8), dtype=np.float64)
out_h0 = np.zeros(8, dtype=np.float64)
for j, (p, q, amplitude) in enumerate(zip(periods, target_phases, amplitudes)):
    x, pulse = 2*j, 2*j+1
    out_W[x, x] = out_W[pulse, x] = 1
    out_W[x, pulse] = out_W[pulse, pulse] = -p
    out_b[x] = 1
    out_b[pulse] = 3-p
    out_h0[x] = (p-1-q) % p
    out_h0[pulse] = float(out_h0[x] == p-1)
    out_V[j, pulse] = amplitude

expected_V = np.zeros((4,19))
expected_V[0,18] = 4
expected_V[1,10] = 1/8
expected_V[2,2] = 16
expected_V[3,5] = 32
assert np.array_equal(W["V"], expected_V)
assert np.array_equal(W["c"], [-1, 3, -1, 3])

np.savez("/work/answer.npz", W=out_W, b=out_b, V=out_V,
         c=W["c"].copy(), h0=out_h0)
np.save("/work/source_start.npy", initial.reshape(1,19))
np.save("/work/target_start.npy", np.pad(out_h0, (0,11)).reshape(1,19))
np.savez("/work/analytic_design.npz", periods=periods,
         source_phases=source_phases, target_phases=target_phases)

print("Periods:", periods)
print("Source pulse phases:", source_phases)
print("Target pulse phases:", target_phases)
print("Target h0:", out_h0)
print("Saved /work/answer.npz")
